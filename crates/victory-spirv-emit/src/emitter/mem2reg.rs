//! Pruned SSA (`DF+ ∩ live_in`) with trivial-phi folding for scalar/vector/struct
//! `Function` locals under `VICTORY_SPIRV_MEM2REG=1`.
use rspirv::binary::Assemble;
use rspirv::dr::{Function, Instruction, Operand, load_bytes};
use rspirv::spirv::{Op, StorageClass};
use victory_spirv::det::{HashMap, HashSet};

pub(crate) fn apply(bytes: &mut Vec<u8>) {
    if std::env::var_os("VICTORY_SPIRV_MEM2REG").is_some_and(|v| v == "1")
        && let Some(out) = run(bytes)
        // Keep the original when promotion fails to pay for its extra incoming edges.
        && out.len() <= bytes.len()
    {
        *bytes = out;
    }
}

fn refs(i: &Instruction) -> impl Iterator<Item = u32> + '_ {
    i.operands.iter().filter_map(Operand::id_ref_any)
}

pub(super) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    // The pinned grammar predates maximal reconvergence and quad control.
    // Preserve the logical-layout prefix verbatim. It cannot refer to locals.
    let mut start = 20;
    while let Some(word) = bytes.get(start..start + 4) {
        let w = u32::from_le_bytes(word.try_into().ok()?);
        if !matches!(
            Op::from_u32(w & 0xffff)?,
            Op::Capability | Op::Extension | Op::ExtInstImport | Op::MemoryModel
                | Op::EntryPoint | Op::ExecutionMode | Op::ExecutionModeId
        ) {
            break;
        }
        if w >> 16 == 0 { return None; }
        start += (w >> 16) as usize * 4;
    }
    let body = [bytes.get(..20)?, bytes.get(start..)?].concat();
    let mut m = load_bytes(body).ok()?;
    let mut bound = m.header.as_ref()?.bound;
    let mut protected = HashSet::default();
    for i in m.global_inst_iter().filter(|i| i.class.opcode != Op::Name) {
        protected.extend(refs(i));
    }
    let mut types = HashSet::default();
    let mut pointers = HashMap::default();
    for i in &m.types_global_values {
        match i.class.opcode {
            Op::TypeInt | Op::TypeBool | Op::TypeFloat | Op::TypeVector | Op::TypeStruct => {
                types.insert(i.result_id?);
            }
            Op::TypePointer if types.contains(&i.operands.get(1)?.id_ref_any()?) => {
                pointers.insert(i.result_id?, i.operands[1].id_ref_any()?);
            }
            _ => {}
        }
    }
    let mut removed = HashSet::default();
    for f in &mut m.functions {
        let Some(cfg) = build_cfg(f) else {
            continue;
        };
        promote(f, &cfg, &pointers, &protected, &mut removed, &mut bound)?;
        sweep(f, &protected, &mut removed);
    }
    if removed.is_empty() {
        return None;
    }
    m.debug_names
        .retain(|i| !refs(i).any(|id| removed.contains(&id)));
    m.header = None;
    let mut out = bytes[..start].to_vec();
    out[12..16].copy_from_slice(&bound.to_le_bytes());
    out.extend(m.assemble().into_iter().flat_map(u32::to_le_bytes));
    Some(out)
}

struct Cfg {
    succs: Vec<Vec<usize>>,
    preds: Vec<Vec<usize>>,
    reachable: Vec<bool>,
    rpo: Vec<usize>,
    idom: Vec<usize>,
    dom_children: Vec<Vec<usize>>,
    df: Vec<Vec<usize>>,
}

fn build_cfg(f: &Function) -> Option<Cfg> {
    let nb = f.blocks.len();
    if nb == 0 { return None; }
    let mut labels = HashMap::default();
    for (b, block) in f.blocks.iter().enumerate() {
        labels.insert(block.label.as_ref()?.result_id?, b);
    }
    let (mut succs, mut preds, mut reachable, mut work) =
        (vec![vec![]; nb], vec![vec![]; nb], vec![false; nb], vec![0usize]);
    while let Some(b) = work.pop() {
        if reachable[b] { continue; }
        reachable[b] = true;
        let term = f.blocks[b].instructions.last()?;
        // Typed references exclude switch case literals, even for 64-bit selectors.
        for t in refs(term).filter_map(|id| labels.get(&id).copied()) {
            if !succs[b].contains(&t) {
                succs[b].push(t);
                preds[t].push(b);
                if !reachable[t] { work.push(t); }
            }
        }
    }
    // Reverse post-order + Cooper-Harvey-Kennedy idoms.
    let (mut vis, mut rpo, mut stack) = (vec![false; nb], Vec::with_capacity(nb), vec![(0usize, 0usize)]);
    while let Some((u, ci)) = stack.last_mut() {
        let node = *u;
        if *ci == 0 {
            if vis[node] { stack.pop(); continue; }
            vis[node] = true;
        }
        if *ci < succs[node].len() {
            let nxt = succs[node][*ci];
            *ci += 1;
            if !vis[nxt] { stack.push((nxt, 0)); }
        } else {
            rpo.push(node);
            stack.pop();
        }
    }
    rpo.reverse();
    let mut rpo_pos = vec![usize::MAX; nb];
    for (pos, &b) in rpo.iter().enumerate() { rpo_pos[b] = pos; }
    let mut idom = vec![usize::MAX; nb];
    idom[0] = 0;
    let intersect = |mut a: usize, mut b: usize, idom: &[usize]| {
        while a != b {
            while rpo_pos[a] > rpo_pos[b] { a = idom[a]; }
            while rpo_pos[b] > rpo_pos[a] { b = idom[b]; }
        }
        a
    };
    let mut chg = true;
    while chg {
        chg = false;
        for &b in rpo.iter().skip(1) {
            let mut ni = usize::MAX;
            for &p in &preds[b] {
                if idom[p] != usize::MAX {
                    ni = if ni == usize::MAX { p } else { intersect(p, ni, &idom) };
                }
            }
            if ni != usize::MAX && idom[b] != ni {
                idom[b] = ni;
                chg = true;
            }
        }
    }
    let mut dom_children = vec![vec![]; nb];
    for &b in rpo.iter().skip(1) {
        if idom[b] != usize::MAX { dom_children[idom[b]].push(b); }
    }
    let mut df = vec![vec![]; nb];
    for &b in &rpo {
        if preds[b].len() < 2 { continue; }
        for &p in &preds[b] {
            if idom[p] == usize::MAX { continue; }
            let mut runner = p;
            while runner != idom[b] {
                if !df[runner].contains(&b) { df[runner].push(b); }
                if runner == idom[runner] { break; }
                runner = idom[runner];
            }
        }
    }
    Some(Cfg { succs, preds, reachable, rpo, idom, dom_children, df })
}

struct Local {
    ty: u32,
    init: Option<u32>,
    def_blks: HashSet<usize>,
    loads: usize,
    stores: usize,
    /// Per-block ordered `(is_store, id)`: `(false, load_res_id)` or `(true, store_val_id)`.
    events: HashMap<usize, Vec<(bool, u32)>>,
}

fn promote(
    f: &mut Function,
    cfg: &Cfg,
    pointers: &HashMap<u32, u32>,
    protected: &HashSet<u32>,
    removed: &mut HashSet<u32>,
    bound: &mut u32,
) -> Option<()> {
    let mut locals = HashMap::default();
    let mut order = vec![];
    for i in &f.blocks[0].instructions {
        if i.class.opcode == Op::Variable
            && i.operands.first() == Some(&Operand::StorageClass(StorageClass::Function))
            && let Some(&ty) = pointers.get(&i.result_type?)
            && !protected.contains(&i.result_id?)
        {
            let init = match i.operands.get(1) {
                Some(op) => Some(op.id_ref_any()?),
                None => None,
            };
            let var = i.result_id?;
            let mut local = Local {
                ty,
                init,
                def_blks: HashSet::default(),
                loads: 0,
                stores: usize::from(init.is_some()),
                events: HashMap::default(),
            };
            if init.is_some() {
                local.def_blks.insert(0);
            }
            order.push(var);
            locals.insert(var, local);
        }
    }
    for (b, block) in f.blocks.iter().enumerate() {
        for i in &block.instructions {
            for (n, operand) in i.operands.iter().enumerate() {
                let Some(id) = operand.id_ref_any() else {
                    continue;
                };
                let Some(local) = locals.get_mut(&id) else {
                    continue;
                };
                if !cfg.reachable[b] {
                    // Dead stores to a promoted local are dropped below; any other use in an
                    // unreachable block would become a dangling reference, so keep the local.
                    if !(i.class.opcode == Op::Store && n == 0 && i.operands.len() == 2) {
                        locals.remove(&id);
                    }
                    continue;
                }
                match (i.class.opcode, n, i.operands.len()) {
                    (Op::Load, 0, 1) if !protected.contains(&i.result_id?) => {
                        local.loads += 1;
                        local.events.entry(b).or_default().push((false, i.result_id?));
                    }
                    (Op::Store, 0, 2) => {
                        local.stores += 1;
                        local.def_blks.insert(b);
                        local
                            .events
                            .entry(b)
                            .or_default()
                            .push((true, i.operands[1].id_ref_any()?));
                    }
                    _ => {
                        locals.remove(&id);
                    }
                }
            }
        }
    }
    let live_in = compute_liveness(cfg, &order, &locals);
    let mut alias = HashMap::default();
    let mut phis = vec![vec![]; cfg.preds.len()];
    let mut next_bound = *bound;
    for (vi, var) in order.into_iter().enumerate() {
        let Some(local) = locals.remove(&var) else {
            continue;
        };
        let Some(live) = live_in.get(&vi) else {
            continue;
        };
        // Skip locals possibly read before any initialization on some path.
        if live[0] {
            continue;
        }
        let Some((loads, joins)) = pruned_ssa(&local, cfg, live) else {
            continue;
        };
        let mem_words = 4 + 4 * local.loads + 3 * local.stores;
        let phi_words: usize = joins.iter().map(|(_, vs)| 3 + 2 * vs.len()).sum();
        if joins.len() > 64 || phi_words > mem_words {
            continue;
        }
        if next_bound as usize + joins.len() > 0x3fffff {
            return None;
        }
        // Check per-block phi cap before committing IDs.
        let mut added: HashMap<usize, usize> = HashMap::default();
        let mut ok = true;
        for &(b, ref vs) in &joins {
            if 3 + 2 * vs.len() > u16::MAX as usize {
                ok = false;
                break;
            }
            let c = added.entry(b).or_insert(0);
            *c += 1;
            if phis[b].len() + *c > 64 {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let mut phi_ids = Vec::with_capacity(joins.len());
        for _ in &joins {
            phi_ids.push(next_bound);
            next_bound += 1;
        }
        let resolve_val = |v: Val| match v {
            Val::Real(id) => id,
            Val::Phi(k) => phi_ids[k],
        };
        for ((b, values), &id) in joins.iter().zip(&phi_ids) {
            let mut args = Vec::with_capacity(values.len() * 2);
            for (&p, &val) in cfg.preds[*b].iter().zip(values) {
                args.push(Operand::IdRef(resolve_val(val)));
                args.push(Operand::IdRef(f.blocks[p].label.as_ref()?.result_id?));
            }
            phis[*b].push(Instruction::new(Op::Phi, Some(local.ty), Some(id), args));
        }
        removed.insert(var);
        for (lid, val) in loads {
            removed.insert(lid);
            alias.insert(lid, resolve_val(val));
        }
    }
    *bound = next_bound;
    for (block, new) in f.blocks.iter_mut().zip(phis) {
        block.instructions.retain(|i| {
            !i.result_id.is_some_and(|id| removed.contains(&id))
                && !(i.class.opcode == Op::Store
                    && refs(i).next().is_some_and(|id| removed.contains(&id)))
        });
        block.instructions.splice(0..0, new);
    }
    for i in f.all_inst_iter_mut() {
        for id in i.operands.iter_mut().filter_map(Operand::id_ref_any_mut) {
            let start = *id;
            while let Some(&v) = alias.get(id) {
                *id = v;
            }
            if start != *id {
                alias.insert(start, *id);
            }
        }
    }
    Some(())
}

fn compute_liveness(
    cfg: &Cfg,
    order: &[u32],
    locals: &HashMap<u32, Local>,
) -> HashMap<usize, Vec<bool>> {
    let nb = cfg.preds.len();
    let mut out = HashMap::default();
    for (vi, var) in order.iter().enumerate() {
        let Some(local) = locals.get(var) else {
            continue;
        };
        let mut gen_live = vec![false; nb];
        let mut kill = vec![false; nb];
        if local.init.is_some() {
            kill[0] = true;
        }
        for (&b, evs) in &local.events {
            for &(is_store, _) in evs {
                if is_store {
                    kill[b] = true;
                } else if !kill[b] {
                    gen_live[b] = true;
                }
            }
        }
        let mut live = vec![false; nb];
        let mut chg = true;
        while chg {
            chg = false;
            for &b in cfg.rpo.iter().rev() {
                let mut lout = false;
                for &s in &cfg.succs[b] {
                    if live[s] {
                        lout = true;
                        break;
                    }
                }
                let lin = gen_live[b] || (lout && !kill[b]);
                if lin != live[b] {
                    live[b] = lin;
                    chg = true;
                }
            }
        }
        out.insert(vi, live);
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Val {
    Real(u32),
    Phi(usize),
}

fn pruned_ssa(local: &Local, cfg: &Cfg, live_in: &[bool]) -> Option<(Vec<(u32, Val)>, Vec<(usize, Vec<Val>)>)> {
    let nb = cfg.preds.len();
    let mut phi_idx_at = vec![usize::MAX; nb];
    let mut phi_blks: Vec<usize> = Vec::new();
    let mut work: Vec<usize> = local.def_blks.iter().copied().collect();
    let mut in_work = vec![false; nb];
    for &b in &work {
        in_work[b] = true;
    }
    while let Some(x) = work.pop() {
        for &y in &cfg.df[x] {
            if phi_idx_at[y] == usize::MAX && live_in[y] {
                phi_idx_at[y] = phi_blks.len();
                phi_blks.push(y);
                if !in_work[y] {
                    in_work[y] = true;
                    work.push(y);
                }
            }
        }
    }
    let mut phi_args: Vec<Vec<Option<Val>>> = phi_blks
        .iter()
        .map(|&b| vec![None; cfg.preds[b].len()])
        .collect();
    let mut pred_pos: HashMap<(usize, usize), usize> = HashMap::default();
    for &pb in &phi_blks {
        for (k, &p) in cfg.preds[pb].iter().enumerate() {
            pred_pos.insert((pb, p), k);
        }
    }
    let mut loads = Vec::with_capacity(local.loads);
    let mut stack: Vec<Val> = Vec::new();
    // Explicit DFS over the dominator tree to avoid stack overflow on huge CFGs.
    let mut dfs: Vec<(usize, usize)> = vec![(0, 0)];
    let mut saved: Vec<usize> = Vec::new();
    while let Some((b, ci)) = dfs.last().copied() {
        if ci == 0 {
            saved.push(stack.len());
            if b == 0
                && let Some(init) = local.init
            {
                stack.push(Val::Real(init));
            }
            if phi_idx_at[b] != usize::MAX {
                stack.push(Val::Phi(phi_idx_at[b]));
            }
            if let Some(evs) = local.events.get(&b) {
                for &(is_store, id) in evs {
                    if is_store {
                        stack.push(Val::Real(id));
                    } else {
                        loads.push((id, *stack.last()?));
                    }
                }
            }
            for &s in &cfg.succs[b] {
                let pi = phi_idx_at[s];
                if pi != usize::MAX {
                    let k = pred_pos[&(s, b)];
                    phi_args[pi][k] = Some(*stack.last()?);
                }
            }
        }
        if ci < cfg.dom_children[b].len() {
            dfs.last_mut().unwrap().1 = ci + 1;
            let ch = cfg.dom_children[b][ci];
            if cfg.idom[ch] == b {
                dfs.push((ch, 0));
            }
        } else {
            dfs.pop();
            stack.truncate(saved.pop().unwrap());
        }
    }
    let mut args: Vec<Vec<Val>> = Vec::with_capacity(phi_args.len());
    for row in phi_args {
        let mut r = Vec::with_capacity(row.len());
        for slot in row {
            r.push(slot?);
        }
        args.push(r);
    }
    // Fold trivial phis: phi(x, x, ..., self) -> x.
    let mut phi_alias: Vec<Option<Val>> = vec![None; phi_blks.len()];
    let resolve = |mut v: Val, pa: &[Option<Val>]| {
        while let Val::Phi(k) = v {
            match pa[k] {
                Some(next) if next != v => v = next,
                _ => break,
            }
        }
        v
    };
    let mut chg = true;
    while chg {
        chg = false;
        for pi in 0..phi_blks.len() {
            if phi_alias[pi].is_some() {
                continue;
            }
            let me = Val::Phi(pi);
            let mut uniq: Option<Val> = None;
            let mut trivial = true;
            for &a in &args[pi] {
                let r = resolve(a, &phi_alias);
                if r == me {
                    continue;
                }
                match uniq {
                    None => uniq = Some(r),
                    Some(u) if u == r => {}
                    Some(_) => {
                        trivial = false;
                        break;
                    }
                }
            }
            if trivial
                && let Some(u) = uniq
            {
                phi_alias[pi] = Some(u);
                chg = true;
            }
        }
    }
    let mut remap = vec![usize::MAX; phi_blks.len()];
    let mut kept: Vec<(usize, Vec<Val>)> = Vec::new();
    for (pi, &b) in phi_blks.iter().enumerate() {
        if phi_alias[pi].is_none() {
            remap[pi] = kept.len();
            kept.push((b, Vec::new()));
        }
    }
    let final_val = |v: Val| match resolve(v, &phi_alias) {
        Val::Real(id) => Val::Real(id),
        Val::Phi(k) => Val::Phi(remap[k]),
    };
    for (pi, (_, dst)) in phi_blks
        .iter()
        .enumerate()
        .filter(|(pi, _)| phi_alias[*pi].is_none())
        .map(|(pi, _)| pi)
        .zip(kept.iter_mut())
    {
        *dst = args[pi].iter().map(|&v| final_val(v)).collect();
    }
    for (_, val) in &mut loads {
        *val = final_val(*val);
    }
    Some((loads, kept))
}

// Mark from observable instructions, including all unknown opcodes. Unlike
// reference counts this also deletes disconnected phi/arithmetic cycles.
fn sweep(f: &mut Function, protected: &HashSet<u32>, removed: &mut HashSet<u32>) {
    let mut pure = HashMap::default();
    let mut work = vec![];
    for i in f.all_inst_iter() {
        let op = i.class.opcode;
        if let Some(id) = i.result_id
            && !protected.contains(&id)
            && (matches!(
                op,
                Op::Phi
                    | Op::CopyObject
                    | Op::CompositeConstruct
                    | Op::CompositeExtract
                    | Op::CompositeInsert
                    | Op::VectorShuffle
                    | Op::VectorExtractDynamic
                    | Op::VectorInsertDynamic
                    | Op::Transpose
            ) || (Op::ConvertFToU as u32..=Op::BitCount as u32).contains(&(op as u32)))
        {
            pure.insert(id, i);
        } else {
            work.extend(refs(i));
        }
    }
    while let Some(id) = work.pop() {
        if let Some(i) = pure.remove(&id) {
            work.extend(refs(i));
        }
    }
    removed.extend(pure.into_keys());
    for block in &mut f.blocks {
        block
            .instructions
            .retain(|i| !i.result_id.is_some_and(|id| removed.contains(&id)));
    }
}
