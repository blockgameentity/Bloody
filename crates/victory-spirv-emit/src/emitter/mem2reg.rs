//! Demand-driven SSA for scalar/vector register locals after reg_opt.
//! Only reads before a block's first write request incoming values. Publish a
//! join's result before visiting its predecessors so loop backedges terminate.
use rspirv::binary::Assemble;
use rspirv::dr::{Function, Instruction, Operand, load_bytes};
use rspirv::spirv::{Op, StorageClass};
use victory_spirv::det::{HashMap, HashSet};

pub(crate) fn apply(bytes: &mut Vec<u8>) {
    if std::env::var_os("VICTORY_SPIRV_MEM2REG").is_some_and(|v| v == "1")
        && let Some(out) = run(bytes)
        // Large phi webs can cost minutes in the driver. Keep the original
        // when promotion fails to pay for its extra incoming edges.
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
            Op::Capability
                | Op::Extension
                | Op::ExtInstImport
                | Op::MemoryModel
                | Op::EntryPoint
                | Op::ExecutionMode
                | Op::ExecutionModeId
        ) {
            break;
        }
        if w >> 16 == 0 {
            return None;
        }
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
        let Some((preds, reachable)) = predecessors(f) else {
            continue;
        };
        promote(
            f,
            &preds,
            &reachable,
            &pointers,
            &protected,
            &mut removed,
            &mut bound,
        )?;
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

fn predecessors(f: &Function) -> Option<(Vec<Vec<usize>>, Vec<bool>)> {
    let mut labels = HashMap::default();
    for (b, block) in f.blocks.iter().enumerate() {
        labels.insert(block.label.as_ref()?.result_id?, b);
    }
    let mut preds = vec![vec![]; f.blocks.len()];
    let mut seen = vec![false; f.blocks.len()];
    let mut work = vec![0];
    while let Some(b) = work.pop() {
        if *seen.get(b)? {
            continue;
        }
        seen[b] = true;
        let term = f.blocks[b].instructions.last()?;
        // Typed references exclude switch case literals, even for 64-bit selectors.
        for t in refs(term).filter_map(|id| labels.get(&id).copied()) {
            if preds[t].last() != Some(&b) {
                preds[t].push(b);
                work.push(t);
            }
        }
    }
    Some((preds, seen))
}

#[derive(Default)]
struct Local {
    ty: u32,
    writes: HashMap<usize, u32>,
    loads: Vec<(usize, u32, Option<u32>)>,
}

fn promote(
    f: &mut Function,
    preds: &[Vec<usize>],
    reachable: &[bool],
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
            let mut local = Local {
                ty,
                ..Default::default()
            };
            if let Some(init) = i.operands.get(1) {
                local.writes.insert(0, init.id_ref_any()?);
            }
            order.push(i.result_id?);
            locals.insert(i.result_id?, local);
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
                if !reachable[b] {
                    // Dead stores to a promoted local are dropped below; any other use in an
                    // unreachable block would become a dangling reference, so keep the local.
                    if !(i.class.opcode == Op::Store && n == 0 && i.operands.len() == 2) {
                        locals.remove(&id);
                    }
                    continue;
                }
                match (i.class.opcode, n, i.operands.len()) {
                    (Op::Load, 0, 1) if !protected.contains(&i.result_id?) => {
                        local
                            .loads
                            .push((b, i.result_id?, local.writes.get(&b).copied()));
                    }
                    (Op::Store, 0, 2) => {
                        local.writes.insert(b, i.operands[1].id_ref_any()?);
                    }
                    _ => {
                        locals.remove(&id);
                    } // escaped or explicit memory access
                }
            }
        }
    }
    let mut alias = HashMap::default();
    let mut phis = vec![vec![]; preds.len()];
    for var in order {
        let Some(local) = locals.remove(&var) else {
            continue;
        };
        let mut next = *bound;
        let write_count = local.writes.len();
        let Some((loads, joins)) = incoming(local, preds, &mut next) else {
            continue;
        };
        if next > 0x3fffff {
            return None;
        }
        // Reject variables whose naive phi web costs more than the memory ops they replace.
        let mem_words = 4 + 4 * loads.len() + 3 * write_count;
        let phi_words: usize = joins.iter().map(|(_, _, _, v)| 3 + 2 * v.len()).sum();
        if joins.len() > 8 || phi_words > mem_words {
            continue;
        }
        // Keep highly connected state-machine joins in memory form.
        let mut staged = Vec::with_capacity(joins.len());
        let mut phi_added: HashMap<usize, usize> = HashMap::default();
        let mut ok = true;
        for (b, ty, id, values) in joins {
            let mut args = vec![];
            for (&p, value) in preds[b].iter().zip(values) {
                args.push(Operand::IdRef(value));
                args.push(Operand::IdRef(f.blocks[p].label.as_ref()?.result_id?));
            }
            if args.len() + 3 > u16::MAX as usize {
                ok = false;
                break;
            }
            let count = phi_added.entry(b).or_insert(0);
            *count += 1;
            if phis[b].len() + *count > 64 {
                ok = false;
                break;
            }
            staged.push((b, Instruction::new(Op::Phi, Some(ty), Some(id), args)));
        }
        if !ok {
            continue;
        }
        *bound = next;
        removed.insert(var);
        for (id, value) in loads {
            removed.insert(id);
            alias.insert(id, value);
        }
        for (b, phi) in staged {
            phis[b].push(phi);
        }
    }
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

type Join = (usize, u32, u32, Vec<u32>);

fn incoming(
    local: Local,
    preds: &[Vec<usize>],
    next: &mut u32,
) -> Option<(Vec<(u32, u32)>, Vec<Join>)> {
    // A block can read its incoming value and then overwrite it. Cache
    // entry values separately from the last store in each predecessor.
    let mut entry = HashMap::default();
    let mut pending = vec![];
    let mut read = |mut b: usize, pending: &mut Vec<(usize, u32)>| -> Option<u32> {
        let mut path = vec![];
        let value = loop {
            if let Some(&v) = entry.get(&b) {
                break v;
            }
            path.push(b);
            match preds[b].as_slice() {
                [] => return None,
                [p] => {
                    if let Some(&v) = local.writes.get(p) {
                        break v;
                    }
                    b = *p;
                }
                _ => {
                    let id = *next;
                    *next += 1;
                    pending.push((b, id));
                    break id;
                }
            }
        };
        for p in path {
            entry.insert(p, value);
        }
        Some(value)
    };
    let mut loads = vec![];
    let mut joins = vec![];
    for (b, id, value) in local.loads {
        loads.push((
            id,
            match value {
                Some(v) => v,
                None => read(b, &mut pending)?,
            },
        ));
    }
    while let Some((b, id)) = pending.pop() {
        let mut values = vec![];
        for &p in &preds[b] {
            values.push(match local.writes.get(&p) {
                Some(&v) => v,
                None => read(p, &mut pending)?,
            });
        }
        joins.push((b, local.ty, id, values));
    }
    Some((loads, joins))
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
