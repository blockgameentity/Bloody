//! Pruned SSA (`DF+ ∩ live_in`) with trivial-phi folding for scalar/vector/struct `Function` locals.
//!
//! `VICTORY_SPIRV_MEM2REG` (keyed in both shader caches): unset = only the bounded pass at the end of the
//! pipeline ([`super::mem2reg_late`]); `1` = also this pass, unbounded, right after `reg_opt`; `0`, `off`,
//! `false` = neither.
use rspirv::binary::Assemble;
use rspirv::dr::{Function, Instruction, Operand, load_bytes};
use rspirv::spirv::{Op, StorageClass};
use victory_spirv::det::{HashMap, HashSet};

use super::mem2reg_cfg::{Cfg, build_cfg};

pub(crate) fn apply(bytes: &mut Vec<u8>) {
    if std::env::var_os("VICTORY_SPIRV_MEM2REG").is_some_and(|v| v == "1")
        && let Some(out) = run(bytes)
        // Keep the original when promotion fails to pay for its extra incoming edges.
        && out.len() <= bytes.len()
    {
        *bytes = out;
    }
}

pub(super) fn refs(i: &Instruction) -> impl Iterator<Item = u32> + '_ {
    i.operands.iter().filter_map(Operand::id_ref_any)
}

pub(super) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    run_in(bytes, None)
}

/// [`run`] over the functions whose ids are in `only` (`None`: every function).
pub(super) fn run_in(bytes: &[u8], only: Option<&HashSet<u32>>) -> Option<Vec<u8>> {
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
        if let Some(only) = only
            && !f.def.as_ref().and_then(|d| d.result_id).is_some_and(|id| only.contains(&id))
        {
            continue;
        }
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
        // A phi must name every predecessor, and an unreachable one has no value to give.
        if joins.iter().any(|(b, _)| cfg.unreachable_pred[*b]) {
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
        // After the block's own phis: ahead of them the driver compiled `7de70a3e` 14 % slower.
        let at = block.instructions.iter().take_while(|i| i.class.opcode == Op::Phi).count();
        block.instructions.splice(at..at, new);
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
    if victory_blood::spirv_opt_v9::enabled() && nb > 0 {
        let elig: Vec<usize> = order.iter().enumerate()
            .filter_map(|(vi, var)| locals.contains_key(var).then_some(vi))
            .collect();
        if elig.is_empty() { return out; }
        let wlen = elig.len().div_ceil(64);
        let mut gen_live = vec![0u64; nb * wlen];
        let mut kill = vec![0u64; nb * wlen];
        for (slot, &vi) in elig.iter().enumerate() {
            let local = &locals[&order[vi]];
            let (wi, bit) = (slot / 64, 1u64 << (slot % 64));
            if local.init.is_some() { kill[wi] |= bit; }
            for (&b, evs) in &local.events {
                let mut killed = b == 0 && local.init.is_some();
                for &(is_store, _) in evs {
                    if is_store { killed = true; kill[b * wlen + wi] |= bit; }
                    else if !killed { gen_live[b * wlen + wi] |= bit; }
                }
            }
        }
        let mut succ_off = Vec::with_capacity(nb + 1);
        let mut pred_off = Vec::with_capacity(nb + 1);
        succ_off.push(0u32); pred_off.push(0u32);
        for b in 0..nb {
            succ_off.push(succ_off[b] + cfg.succs[b].len() as u32);
            pred_off.push(pred_off[b] + cfg.preds[b].len() as u32);
        }
        let mut succ_dst = Vec::with_capacity(succ_off[nb] as usize);
        let mut pred_dst = Vec::with_capacity(pred_off[nb] as usize);
        for b in 0..nb {
            for &s in &cfg.succs[b] { succ_dst.push(s as u32); }
            for &p in &cfg.preds[b] { pred_dst.push(p as u32); }
        }
        let mut live_in = vec![0u64; nb * wlen];
        let mut dirty = vec![0u8; nb];
        let mut next_dirty = vec![0u8; nb];
        if victory_blood::spirv_opt_v9::m2r_liveness_avx2(
            nb, wlen, &succ_off, &succ_dst, &pred_off, &pred_dst,
            &gen_live, &kill, &mut live_in, &mut dirty, &mut next_dirty,
        ) {
            for (slot, &vi) in elig.iter().enumerate() {
                let (wi, bit) = (slot / 64, 1u64 << (slot % 64));
                let lv: Vec<bool> = (0..nb).map(|b| (live_in[b * wlen + wi] & bit) != 0).collect();
                out.insert(vi, lv);
            }
            return out;
        }
    }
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

#[allow(clippy::type_complexity)] fn pruned_ssa(local: &Local, cfg: &Cfg, live_in: &[bool]) -> Option<(Vec<(u32, Val)>, Vec<(usize, Vec<Val>)>)> {
    let nb = cfg.preds.len();
    let mut phi_idx_at = vec![usize::MAX; nb];
    let mut phi_blks: Vec<usize> = Vec::new();
    let mut work: Vec<usize> = local.def_blks.iter().copied().collect();
    work.sort_unstable();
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
