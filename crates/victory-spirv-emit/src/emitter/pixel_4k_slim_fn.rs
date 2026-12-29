//! Cross-block scalar/vector `Function`-variable liveness DSE, intra-block
//! store-to-load forwarding, redundant same-value store elimination, and dead
//! variable removal for [`super::pixel_4k_slim`].
//!
//! Uses arbitrary-width `Vec<u64>` bitsets so pixel shaders with 50–200+
//! `Function` variables (like `a08d5ded` and `4768db2b`) are handled without
//! truncation.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{find_functions, to_words};
use super::ir::{
    OP_ACCESS_CHAIN, OP_CALL, OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED, OP_IN_BOUNDS_ACCESS_CHAIN,
    OP_LOAD, OP_STORE, OP_VARIABLE, build_cfg, rebuild_module, resolve_id, rewrite_inst,
    scan_mod_meta, serialize_fn, split_fn,
};

#[derive(Clone, Copy, Default)]
pub(super) struct FnMemStats {
    pub(super) stores_dead: usize,
    pub(super) loads_fwd: usize,
    pub(super) vars_dropped: usize,
}

#[derive(Clone, PartialEq, Eq)]
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn zeros(n_bits: usize) -> Self {
        Self { words: vec![0u64; n_bits.div_ceil(64)] }
    }

    #[inline]
    fn get(&self, i: usize) -> bool {
        (self.words[i / 64] & (1u64 << (i % 64))) != 0
    }

    #[inline]
    fn set(&mut self, i: usize) {
        self.words[i / 64] |= 1u64 << (i % 64);
    }

    #[inline]
    fn clear(&mut self, i: usize) {
        self.words[i / 64] &= !(1u64 << (i % 64));
    }

    fn union_from(&mut self, other: &Self) {
        for (a, &b) in self.words.iter_mut().zip(&other.words) {
            *a |= b;
        }
    }

    fn assign_gen_kill(&mut self, gen_set: &Self, kill: &Self, out: &Self) -> bool {
        let mut changed = false;
        for i in 0..self.words.len() {
            let v = gen_set.words[i] | (out.words[i] & !kill.words[i]);
            if self.words[i] != v {
                self.words[i] = v;
                changed = true;
            }
        }
        changed
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, FnMemStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_mod_meta(&w, &insts);
    if meta.first_fn >= insts.len() {
        return None;
    }
    let fns = find_functions(&insts);
    let mut stats = FnMemStats::default();
    let mut fn_words: Vec<Vec<u32>> = Vec::with_capacity(fns.len());
    let mut any_changed = false;

    for &(fstart, fend) in &fns {
        let (mut header, mut blocks) = split_fn(&w, &insts, fstart, fend);
        if blocks.is_empty() {
            fn_words.push(serialize_fn(&header, &blocks));
            continue;
        }

        // Gather non-escaped `Function` variables (not referenced by AccessChain,
        // CopyMemory, Call args, or any instruction other than plain Load/Store).
        let mut var_type: HashMap<u32, u32> = HashMap::default();
        let mut all_vars: Vec<u32> = Vec::new();
        for ins in &blocks[0].insts {
            if ins[0] & 0xffff == OP_VARIABLE && ins.len() >= 4 && ins[3] == StorageClass::Function as u32 {
                let pointee = meta.type_of.get(&ins[1]).copied().unwrap_or(0);
                var_type.insert(ins[2], pointee);
                all_vars.push(ins[2]);
            }
        }
        if all_vars.is_empty() {
            fn_words.push(serialize_fn(&header, &blocks));
            continue;
        }
        let mut escaped: HashSet<u32> = HashSet::default();
        for b in &blocks {
            for ins in &b.insts {
                let op = ins[0] & 0xffff;
                match op {
                    OP_VARIABLE => {}
                    OP_LOAD if ins.len() == 4 => {
                        // Plain unflagged OpLoad: result=ins[2], ptr=ins[3].
                        // If flagged (volatile/nontemporal/aligned), still ok unless volatile.
                    }
                    OP_LOAD if ins.len() >= 5 && (ins[4] & 0x1) != 0 => {
                        escaped.insert(ins[3]);
                    }
                    OP_LOAD => {}
                    OP_STORE if ins.len() == 3 => {}
                    OP_STORE if ins.len() >= 4 && (ins[3] & 0x1) != 0 => {
                        escaped.insert(ins[1]);
                    }
                    OP_STORE => {
                        if var_type.contains_key(&ins[2]) {
                            escaped.insert(ins[2]);
                        }
                    }
                    OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_COPY_MEMORY
                    | OP_COPY_MEMORY_SIZED | OP_CALL => {
                        for &id in &ins[1..] {
                            if var_type.contains_key(&id) {
                                escaped.insert(id);
                            }
                        }
                    }
                    _ => {
                        let def_idx = defined_id_index(op as u16).flatten().unwrap_or(usize::MAX);
                        for (k, &id) in ins[1..].iter().enumerate() {
                            if k != def_idx && var_type.contains_key(&id) {
                                escaped.insert(id);
                            }
                        }
                    }
                }
            }
        }
        let tracked: Vec<u32> = all_vars.into_iter().filter(|v| !escaped.contains(v)).collect();
        if tracked.is_empty() {
            fn_words.push(serialize_fn(&header, &blocks));
            continue;
        }
        let var_idx: HashMap<u32, usize> =
            tracked.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let n_vars = tracked.len();
        let mut fn_changed = false;

        // 1. Intra-block store-to-load forwarding & redundant same-value store elim.
        let mut repl: HashMap<u32, u32> = HashMap::default();
        for b in &mut blocks {
            let mut known: HashMap<u32, u32> = HashMap::default();
            let mut kept = Vec::with_capacity(b.insts.len());
            for ins in b.insts.drain(..) {
                let op = ins[0] & 0xffff;
                if op == OP_LOAD && ins.len() >= 4 {
                    let (ty, res, ptr) = (ins[1], ins[2], ins[3]);
                    if var_idx.contains_key(&ptr) && var_type.get(&ptr).copied() == Some(ty) {
                        if let Some(&val) = known.get(&ptr) {
                            repl.insert(res, val);
                            stats.loads_fwd += 1;
                            fn_changed = true;
                            continue;
                        }
                        known.insert(ptr, res);
                    }
                    kept.push(ins);
                } else if op == OP_STORE && ins.len() >= 3 {
                    let (ptr, val) = (ins[1], ins[2]);
                    if var_idx.contains_key(&ptr) {
                        let resolved = resolve_id(&repl, val);
                        if known.get(&ptr).copied() == Some(resolved) {
                            stats.stores_dead += 1;
                            fn_changed = true;
                            continue;
                        }
                        known.insert(ptr, resolved);
                    }
                    kept.push(ins);
                } else {
                    kept.push(ins);
                }
            }
            b.insts = kept;
        }
        if !repl.is_empty() {
            for b in &mut blocks {
                for ins in &mut b.insts {
                    rewrite_inst(ins, &repl);
                }
            }
            for h in &mut header {
                rewrite_inst(h, &repl);
            }
        }

        // 2. Exact backward liveness dead-store elimination.
        let cfg = build_cfg(&blocks);
        let nb = blocks.len();
        let mut use_b = vec![BitSet::zeros(n_vars); nb];
        let mut def_b = vec![BitSet::zeros(n_vars); nb];
        for (bi, b) in blocks.iter().enumerate() {
            if !cfg.reachable[bi] {
                continue;
            }
            for ins in &b.insts {
                let op = ins[0] & 0xffff;
                if op == OP_LOAD && ins.len() >= 4 {
                    if let Some(&vi) = var_idx.get(&ins[3])
                        && !def_b[bi].get(vi)
                    {
                        use_b[bi].set(vi);
                    }
                } else if op == OP_STORE
                    && ins.len() >= 3
                    && let Some(&vi) = var_idx.get(&ins[1])
                {
                    def_b[bi].set(vi);
                }
            }
        }
        let mut live_in = vec![BitSet::zeros(n_vars); nb];
        let mut live_out = vec![BitSet::zeros(n_vars); nb];
        let mut changed = true;
        while changed {
            changed = false;
            for &bi in cfg.rpo.iter().rev() {
                let mut out = BitSet::zeros(n_vars);
                for &s in &cfg.succs[bi] {
                    out.union_from(&live_in[s]);
                }
                live_out[bi] = out;
                if live_in[bi].assign_gen_kill(&use_b[bi], &def_b[bi], &live_out[bi]) {
                    changed = true;
                }
            }
        }
        for (bi, b) in blocks.iter_mut().enumerate() {
            if !cfg.reachable[bi] {
                continue;
            }
            let mut live = live_out[bi].clone();
            let mut keep = vec![true; b.insts.len()];
            for idx in (0..b.insts.len()).rev() {
                let ins = &b.insts[idx];
                let op = ins[0] & 0xffff;
                if op == OP_LOAD && ins.len() >= 4 {
                    if let Some(&vi) = var_idx.get(&ins[3]) {
                        live.set(vi);
                    }
                } else if op == OP_STORE
                    && ins.len() >= 3
                    && let Some(&vi) = var_idx.get(&ins[1])
                {
                    if !live.get(vi) {
                        keep[idx] = false;
                        stats.stores_dead += 1;
                        fn_changed = true;
                    } else {
                        live.clear(vi);
                    }
                }
            }
            if keep.iter().any(|&k| !k) {
                let mut next = Vec::with_capacity(b.insts.len());
                for (ins, k) in b.insts.drain(..).zip(keep) {
                    if k {
                        next.push(ins);
                    }
                }
                b.insts = next;
            }
        }

        // 3. Remove dead tracked `Function` variables with zero remaining loads/stores.
        let mut used_vars: HashSet<u32> = HashSet::default();
        for b in &blocks {
            for ins in &b.insts {
                let op = ins[0] & 0xffff;
                if op == OP_LOAD && ins.len() >= 4 {
                    used_vars.insert(ins[3]);
                } else if op == OP_STORE && ins.len() >= 3 {
                    used_vars.insert(ins[1]);
                }
            }
        }
        let before_len = blocks[0].insts.len();
        blocks[0].insts.retain(|ins| {
            let op = ins[0] & 0xffff;
            if op == OP_VARIABLE && ins.len() >= 4 && var_idx.contains_key(&ins[2]) {
                used_vars.contains(&ins[2])
            } else {
                true
            }
        });
        let dropped = before_len - blocks[0].insts.len();
        if dropped > 0 {
            stats.vars_dropped += dropped;
            fn_changed = true;
        }
        if fn_changed {
            any_changed = true;
        }
        fn_words.push(serialize_fn(&header, &blocks));
    }

    if !any_changed {
        return None;
    }
    Some((rebuild_module(&w, &insts, meta.first_fn, &fns, &fn_words, meta.next_bound), stats))
}
