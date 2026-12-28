//! Live Rust vs Matched-Algorithm Safe Rust vs Blood (`blood/kernels/spirv_opt.blood`)
//! on real cached GTA VI SPIR-V modules (`cfg_dom_intervals`, `live_gate_init`, `live_gate_admit`).
use std::collections::{HashMap, HashSet, VecDeque};
use std::hint::black_box;
use std::time::Instant;

use victory_blood::spirv_opt::{self, DomScratch, GateScratch};
use victory_spirv::ops::Op;
use victory_spirv::opt::{defined_id_index, rewrite_uses};

const OP_LABEL: u32 = Op::Label as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_BRANCH: u32 = Op::Branch as u32;
const OP_BRANCH_CONDITIONAL: u32 = Op::BranchConditional as u32;
const OP_SWITCH: u32 = Op::Switch as u32;
const OP_FUNCTION: u32 = Op::Function as u32;
const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
const END_BIT: u32 = 0x8000_0000;
const BLK_MASK: u32 = 0x7fff_ffff;
const NONE: u32 = u32::MAX;

struct Workload {
    name: String,
    reach: Vec<bool>,
    reach_u8: Vec<u8>,
    preds: Vec<Vec<usize>>,
    pred_off: Vec<u32>,
    pred_dst: Vec<u32>,
    val_def: Vec<u32>,
    val_w: Vec<u32>,
    use_off: Vec<u32>,
    use_blk: Vec<u32>,
}

fn load_workload(name: &str, path: &str) -> Option<Workload> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 24 || bytes.len() % 4 != 0 { return None; }
    let w: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
    let mut insts = Vec::with_capacity(w.len() / 4);
    let mut at = 5;
    while at < w.len() {
        let len = (w[at] >> 16) as usize;
        if len == 0 || at + len > w.len() { return None; }
        insts.push((w[at] & 0xffff, at, len));
        at += len;
    }
    let mut best_fn = (0usize, 0usize);
    let mut i = 0;
    while i < insts.len() {
        if insts[i].0 == OP_FUNCTION {
            let s = i;
            i += 1;
            while i < insts.len() && insts[i].0 != OP_FUNCTION_END { i += 1; }
            if i < insts.len() && i - s > best_fn.1 - best_fn.0 { best_fn = (s, i); }
        }
        i += 1;
    }
    let (fs, fe) = best_fn;
    let mut blocks: Vec<(u32, usize, usize)> = Vec::new();
    let mut bi = fs;
    while bi < fe {
        if insts[bi].0 == OP_LABEL {
            let lbl = w[insts[bi].1 + 1];
            let mut bj = bi + 1;
            while bj < fe && insts[bj].0 != OP_LABEL { bj += 1; }
            blocks.push((lbl, bi + 1, bj));
            bi = bj;
        } else {
            bi += 1;
        }
    }
    let n = blocks.len();
    let lbl_to_bi: HashMap<u32, usize> = blocks.iter().enumerate().map(|(k, b)| (b.0, k)).collect();
    let mut preds = vec![Vec::new(); n];
    let mut succs = vec![Vec::new(); n];
    for (k, &(_, bs, be)) in blocks.iter().enumerate() {
        if be <= bs { continue; }
        let (op, at, len) = insts[be - 1];
        let o = &w[at + 1..at + len];
        let mut add = |to: u32| {
            if let Some(&t) = lbl_to_bi.get(&to) {
                succs[k].push(t);
                preds[t].push(k);
            }
        };
        match op {
            OP_BRANCH if !o.is_empty() => add(o[0]),
            OP_BRANCH_CONDITIONAL if o.len() >= 3 => { add(o[1]); add(o[2]); }
            OP_SWITCH if o.len() >= 2 => {
                add(o[1]);
                for pair in o[2..].as_chunks::<2>().0 { add(pair[1]); }
            }
            _ => {}
        }
    }
    let mut reach = vec![false; n];
    let mut q = VecDeque::new();
    reach[0] = true;
    q.push_back(0usize);
    while let Some(u) = q.pop_front() {
        for &v in &succs[u] {
            if !reach[v] { reach[v] = true; q.push_back(v); }
        }
    }
    let reach_u8: Vec<u8> = reach.iter().map(|&r| u8::from(r)).collect();
    let mut pred_off = Vec::with_capacity(n + 1);
    let mut pred_dst = Vec::new();
    for ps in &preds {
        pred_off.push(pred_dst.len() as u32);
        for &p in ps { pred_dst.push(p as u32); }
    }
    pred_off.push(pred_dst.len() as u32);

    // Extract SSA defs and uses.
    let mut id_to_idx: HashMap<u32, usize> = HashMap::new();
    let mut val_def = Vec::new();
    let mut val_w = Vec::new();
    for (b, &(_, bs, be)) in blocks.iter().enumerate() {
        for &inst in &insts[bs..be] {
            if inst.0 != OP_VARIABLE && inst.0 != OP_LABEL
                && let Some(Some(di)) = defined_id_index(inst.0 as u16)
                && di + 1 < inst.2
            {
                let id = w[inst.1 + 1 + di];
                let idx = val_def.len();
                id_to_idx.insert(id, idx);
                val_def.push(b as u32);
                val_w.push(1u32);
            }
        }
    }
    let m = val_def.len();
    let mut uses: Vec<Vec<u32>> = vec![Vec::new(); m];
    let mut buf = Vec::new();
    for (b, &(_, bs, be)) in blocks.iter().enumerate() {
        for &inst in &insts[bs..be] {
            let o = &w[inst.1 + 1..inst.1 + inst.2];
            if inst.0 == OP_PHI && o.len() >= 3 {
                for pair in o[2..].as_chunks::<2>().0 {
                    if let (Some(&vi), Some(&p)) = (id_to_idx.get(&pair[0]), lbl_to_bi.get(&pair[1])) {
                        uses[vi].push((p as u32) | END_BIT);
                    }
                }
            } else {
                buf.clear();
                buf.extend_from_slice(o);
                if !rewrite_uses(inst.0 as u16, &mut buf, |id| {
                    if let Some(&vi) = id_to_idx.get(&id) { uses[vi].push(b as u32); }
                    id
                }) {
                    for &id in o {
                        if let Some(&vi) = id_to_idx.get(&id) { uses[vi].push(b as u32); }
                    }
                }
            }
        }
    }
    let mut use_off = Vec::with_capacity(m + 1);
    let mut use_blk = Vec::new();
    for u in &uses {
        use_off.push(use_blk.len() as u32);
        use_blk.extend_from_slice(u);
    }
    use_off.push(use_blk.len() as u32);

    Some(Workload { name: name.to_string(), reach, reach_u8, preds, pred_off, pred_dst, val_def, val_w, use_off, use_blk })
}

// --- Matched-algorithm safe Rust: cfg_dom_intervals ---
#[allow(clippy::too_many_arguments)] // mirrors Blood cfg_dom_intervals kernel buffers
fn matched_cfg_dom_intervals(
    reach: &[u8], pred_off: &[u32], pred_dst: &[u32],
    succ_off: &mut [u32], succ_dst: &mut [u32], cursor: &mut [u32],
    order: &mut [u32], rpo: &mut [u32], stack_u: &mut [u32], stack_i: &mut [u32],
    idom: &mut [u32], span_s: &mut [u32], span_e: &mut [u32],
) {
    let n = reach.len();
    cursor[..n].fill(0);
    rpo[..n].fill(NONE);
    idom[..n].fill(NONE);
    span_s[..n].fill(NONE);
    span_e[..n].fill(NONE);
    for v in 1..n {
        if reach[v] != 0 {
            for &p in &pred_dst[pred_off[v] as usize..pred_off[v + 1] as usize] {
                cursor[p as usize] += 1;
            }
        }
    }
    let mut acc = 0u32;
    for i in 0..n {
        succ_off[i] = acc;
        let c = cursor[i];
        cursor[i] = acc;
        acc += c;
    }
    succ_off[n] = acc;
    for v in 1..n {
        if reach[v] != 0 {
            for &p in &pred_dst[pred_off[v] as usize..pred_off[v + 1] as usize] {
                let pos = cursor[p as usize] as usize;
                succ_dst[pos] = v as u32;
                cursor[p as usize] += 1;
            }
        }
    }
    let mut ord_len = 0usize;
    let mut sp = 1usize;
    stack_u[0] = 0;
    stack_i[0] = succ_off[0];
    rpo[0] = 0;
    while sp > 0 {
        let top = sp - 1;
        let u = stack_u[top] as usize;
        let cur = stack_i[top];
        if cur < succ_off[u + 1] {
            stack_i[top] = cur + 1;
            let w = succ_dst[cur as usize] as usize;
            if rpo[w] == NONE {
                rpo[w] = 0;
                stack_u[sp] = w as u32;
                stack_i[sp] = succ_off[w];
                sp += 1;
            }
        } else {
            order[ord_len] = u as u32;
            ord_len += 1;
            sp = top;
        }
    }
    order[..ord_len].reverse();
    rpo[..n].fill(NONE);
    for (k, &u) in order[..ord_len].iter().enumerate() { rpo[u as usize] = k as u32; }
    idom[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for &vb_u in &order[1..ord_len] {
            let vb = vb_u as usize;
            let mut new_d = NONE;
            for &p in &pred_dst[pred_off[vb] as usize..pred_off[vb + 1] as usize] {
                if idom[p as usize] == NONE { continue; }
                new_d = if new_d == NONE { p } else {
                    let (mut a, mut b) = (p, new_d);
                    while a != b {
                        while rpo[a as usize] > rpo[b as usize] { a = idom[a as usize]; }
                        while rpo[b as usize] > rpo[a as usize] { b = idom[b as usize]; }
                    }
                    a
                };
            }
            if new_d != NONE && idom[vb] != new_d { idom[vb] = new_d; changed = true; }
        }
    }
    cursor[..n].fill(0);
    for &d in &idom[1..n] {
        if d != NONE { cursor[d as usize] += 1; }
    }
    let mut acc = 0u32;
    for i in 0..n {
        succ_off[i] = acc;
        let c = cursor[i];
        cursor[i] = acc;
        acc += c;
    }
    succ_off[n] = acc;
    for (v, &d) in idom.iter().enumerate().take(n).skip(1) {
        if d != NONE {
            let pos = cursor[d as usize] as usize;
            succ_dst[pos] = v as u32;
            cursor[d as usize] += 1;
        }
    }
    let mut next_t = 0u32;
    sp = 1;
    stack_u[0] = 0;
    stack_i[0] = succ_off[0];
    span_s[0] = next_t;
    next_t += 1;
    while sp > 0 {
        let top = sp - 1;
        let u = stack_u[top] as usize;
        let cur = stack_i[top];
        if cur < succ_off[u + 1] {
            stack_i[top] = cur + 1;
            let c = succ_dst[cur as usize] as usize;
            span_s[c] = next_t;
            next_t += 1;
            stack_u[sp] = c as u32;
            stack_i[sp] = succ_off[c];
            sp += 1;
        } else {
            span_e[u] = next_t;
            sp = top;
        }
    }
}

// --- Live Rust: cfg_dom::Intervals::build (verbatim) ---
fn live_cfg_dom_intervals(reach: &[bool], preds: &[Vec<usize>]) -> (Vec<usize>, Vec<(usize, usize)>) {
    let n = reach.len();
    let mut succs = vec![Vec::new(); n];
    for (v, ps) in preds.iter().enumerate() {
        if v == 0 || !reach[v] { continue; }
        for &p in ps { succs[p].push(v); }
    }
    let mut order = Vec::new();
    let mut seen = vec![false; n];
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(top) = stack.last_mut() {
        let (u, i) = *top;
        if i < succs[u].len() {
            top.1 += 1;
            let v = succs[u][i];
            if !seen[v] { seen[v] = true; stack.push((v, 0)); }
        } else { order.push(u); stack.pop(); }
    }
    order.reverse();
    let mut rpo = vec![usize::MAX; n];
    for (k, &u) in order.iter().enumerate() { rpo[u] = k; }
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for &v in order.iter().skip(1) {
            let mut new = usize::MAX;
            for &p in &preds[v] {
                if idom[p] == usize::MAX { continue; }
                new = if new == usize::MAX { p } else {
                    let (mut a, mut b) = (p, new);
                    while a != b {
                        while rpo[a] > rpo[b] { a = idom[a]; }
                        while rpo[b] > rpo[a] { b = idom[b]; }
                    }
                    a
                };
            }
            if new != usize::MAX && idom[v] != new { idom[v] = new; changed = true; }
        }
    }
    let mut children = vec![Vec::new(); n];
    for (v, &d) in idom.iter().enumerate() {
        if v != 0 && d != usize::MAX { children[d].push(v); }
    }
    let mut spans = vec![(usize::MAX, usize::MAX); n];
    let mut st = vec![(0usize, false)];
    let mut next = 0;
    while let Some((u, closing)) = st.pop() {
        if closing { spans[u].1 = next; } else {
            spans[u].0 = next; next += 1;
            st.push((u, true));
            st.extend(children[u].iter().map(|&v| (v, false)));
        }
    }
    (idom, spans)
}

// --- Live Rust: hoist_gate::live loop (verbatim) ---
fn live_gate_init_rust(preds: &[Vec<usize>], val_def: &[u32], val_w: &[u32], use_off: &[u32], use_blk: &[u32]) -> (Vec<u32>, Vec<u32>, usize) {
    let n = preds.len();
    let mut top = vec![0u32; n];
    let mut end = vec![0u32; n];
    let mut pairs = 0usize;
    for vi in 0..val_def.len() {
        let w = val_w[vi];
        let (us, ue) = (use_off[vi] as usize, use_off[vi + 1] as usize);
        if w == 0 || us == ue { continue; }
        let def = val_def[vi] as usize;
        let mut ltop = HashSet::new();
        let mut lend = HashSet::new();
        let mut todo = Vec::new();
        for &raw in &use_blk[us..ue] {
            let b = (raw & BLK_MASK) as usize;
            if raw & END_BIT != 0 { lend.insert(b); }
            if b != def && ltop.insert(b) { todo.push(b); }
        }
        while let Some(b) = todo.pop() {
            for &p in &preds[b] {
                lend.insert(p);
                if p != def && ltop.insert(p) { todo.push(p); }
            }
        }
        for b in ltop { top[b] += w; }
        for b in lend { end[b] += w; pairs += 1; }
    }
    (top, end, pairs)
}

// --- Matched-algorithm safe Rust: live_gate_init ---
#[allow(clippy::too_many_arguments)]
fn matched_live_gate_init(
    pred_off: &[u32], pred_dst: &[u32], val_def: &[u32], val_w: &[u32], use_off: &[u32], use_blk: &[u32],
    seen_top: &mut [u32], seen_end: &mut [u32], stack: &mut [u32],
    top: &mut [u32], end: &mut [u32], pair_blk: &mut [u32], pair_val: &mut [u32],
) -> usize {
    let n = top.len();
    seen_top[..n].fill(0);
    seen_end[..n].fill(0);
    let mut epoch = 0u32;
    let mut pair_n = 0usize;
    let p_cap = pair_blk.len();
    for vi in 0..val_def.len() {
        let w = val_w[vi];
        let (us, ue) = (use_off[vi] as usize, use_off[vi + 1] as usize);
        if w == 0 || us >= ue { continue; }
        let def = val_def[vi];
        if use_blk[us..ue].iter().all(|&raw| (raw & END_BIT) == 0 && raw == def) { continue; }
        epoch = epoch.wrapping_add(1);
        if epoch == 0 { seen_top[..n].fill(0); seen_end[..n].fill(0); epoch = 1; }
        let mut sp = 0usize;
        let def_u = def as usize;
        for &raw in &use_blk[us..ue] {
            let b = (raw & BLK_MASK) as usize;
            if (raw & END_BIT) != 0 && seen_end[b] != epoch {
                seen_end[b] = epoch;
                end[b] += w;
                if pair_n < p_cap { pair_blk[pair_n] = b as u32; pair_val[pair_n] = vi as u32; }
                pair_n += 1;
            }
            if b != def_u && seen_top[b] != epoch {
                seen_top[b] = epoch;
                top[b] += w;
                stack[sp] = b as u32;
                sp += 1;
            }
        }
        while sp > 0 {
            sp -= 1;
            let u = stack[sp] as usize;
            for &p_u in &pred_dst[pred_off[u] as usize..pred_off[u + 1] as usize] {
                let p = p_u as usize;
                if seen_end[p] != epoch {
                    seen_end[p] = epoch;
                    end[p] += w;
                    if pair_n < p_cap { pair_blk[pair_n] = p_u; pair_val[pair_n] = vi as u32; }
                    pair_n += 1;
                }
                if p != def_u && seen_top[p] != epoch {
                    seen_top[p] = epoch;
                    top[p] += w;
                    stack[sp] = p_u;
                    sp += 1;
                }
            }
        }
    }
    pair_n
}

fn bench_ms(reps: usize, mut f: impl FnMut()) -> f64 {
    f(); // warmup
    let t0 = Instant::now();
    for _ in 0..reps { f(); }
    t0.elapsed().as_secs_f64() * 1000.0 / reps as f64
}

fn main() {
    for (name, path) in [
        ("50k", "/tmp/spv_probe/50k.spv"),
        ("344k", "/tmp/spv_probe/344k.spv"),
        ("1309k", "/tmp/spv_probe/1309k.spv"),
        ("2000k", "/tmp/spv_probe/2000k.spv"),
        ("2800k", "/tmp/spv_probe/2800k.spv"),
    ] {
        let Some(wl) = load_workload(name, path) else { println!("missing {path}"); continue; };
        let n = wl.reach.len();
        let e = wl.pred_dst.len();
        println!("=== {} (blocks={}, edges={}, vals={}, uses={}) ===", wl.name, n, e, wl.val_def.len(), wl.use_blk.len());

        // 1. cfg_dom_intervals
        let (li, ls) = live_cfg_dom_intervals(&wl.reach, &wl.preds);
        let (mut succ_off, mut succ_dst, mut cursor, mut order, mut rpo, mut su, mut si) =
            (vec![0u32; n + 1], vec![0u32; e], vec![0u32; n], vec![0u32; n], vec![0u32; n], vec![0u32; n], vec![0u32; n]);
        let (mut midom, mut ms, mut me) = (vec![0u32; n], vec![0u32; n], vec![0u32; n]);
        matched_cfg_dom_intervals(&wl.reach_u8, &wl.pred_off, &wl.pred_dst, &mut succ_off, &mut succ_dst, &mut cursor, &mut order, &mut rpo, &mut su, &mut si, &mut midom, &mut ms, &mut me);
        let mut dsc = DomScratch::default();
        let (mut bidom, mut bs, mut be) = (vec![0u32; n], vec![0u32; n], vec![0u32; n]);
        assert!(spirv_opt::cfg_dom_intervals(&wl.reach_u8, &wl.pred_off, &wl.pred_dst, &mut dsc, &mut bidom, &mut bs, &mut be));
        assert_eq!(midom, bidom, "idom parity");
        for i in 0..n {
            assert_eq!(li[i] == usize::MAX, bidom[i] == NONE, "reach parity at {i}");
            if li[i] != usize::MAX { assert_eq!(li[i], bidom[i] as usize, "idom value parity at {i}"); }
            assert_eq!(ms[i], bs[i], "span_s parity at {i}");
            assert_eq!(me[i], be[i], "span_e parity at {i}");
        }
        // Verify dominance relation matches verbatim.
        let step = (n / 64).max(1);
        for h in (0..n).step_by(step) {
            for u in (0..n).step_by(step) {
                let live_dom = ls[h].0 != usize::MAX && (ls[h].0..ls[h].1).contains(&ls[u].0);
                let blood_dom = bs[h] != NONE && bs[h] <= bs[u] && bs[u] < be[h];
                assert_eq!(live_dom, blood_dom, "dominance parity h={h} u={u}");
            }
        }
        let dom_reps = if n < 1000 { 200 } else if n < 4000 { 50 } else { 20 };
        let t_live_dom = bench_ms(dom_reps, || { black_box(live_cfg_dom_intervals(&wl.reach, &wl.preds)); });
        let t_match_dom = bench_ms(dom_reps, || {
            matched_cfg_dom_intervals(&wl.reach_u8, &wl.pred_off, &wl.pred_dst, &mut succ_off, &mut succ_dst, &mut cursor, &mut order, &mut rpo, &mut su, &mut si, &mut midom, &mut ms, &mut me);
            black_box((&midom, &ms, &me));
        });
        let t_blood_dom = bench_ms(dom_reps, || {
            black_box(spirv_opt::cfg_dom_intervals(&wl.reach_u8, &wl.pred_off, &wl.pred_dst, &mut dsc, &mut bidom, &mut bs, &mut be));
        });
        println!("  cfg_dom_intervals:  live={t_live_dom:>7.3} ms  matched={t_match_dom:>7.3} ms  blood={t_blood_dom:>7.3} ms  (vs live {:.2}x, vs matched {:.2}x)",
            t_live_dom / t_blood_dom, t_match_dom / t_blood_dom);

        // 2. live_gate_init
        let (lt, le, lpairs) = live_gate_init_rust(&wl.preds, &wl.val_def, &wl.val_w, &wl.use_off, &wl.use_blk);
        let (mut seen_t, mut seen_e, mut st) = (vec![0u32; n], vec![0u32; n], vec![0u32; n]);
        let (mut mt, mut me2) = (vec![0u32; n], vec![0u32; n]);
        let (mut pb, mut pv) = (vec![0u32; lpairs + 16], vec![0u32; lpairs + 16]);
        let mp = matched_live_gate_init(&wl.pred_off, &wl.pred_dst, &wl.val_def, &wl.val_w, &wl.use_off, &wl.use_blk, &mut seen_t, &mut seen_e, &mut st, &mut mt, &mut me2, &mut pb, &mut pv);
        let mut gsc = GateScratch::default();
        let (mut bt, mut be2) = (vec![0u32; n], vec![0u32; n]);
        let bp = spirv_opt::live_gate_init(&wl.pred_off, &wl.pred_dst, &wl.val_def, &wl.val_w, &wl.use_off, &wl.use_blk, &mut gsc, &mut bt, &mut be2, &mut pb, &mut pv).unwrap();
        assert_eq!(mp, lpairs); assert_eq!(bp, lpairs);
        assert_eq!(lt, mt); assert_eq!(lt, bt);
        assert_eq!(le, me2); assert_eq!(le, be2);

        let g_reps = if n < 1000 { 20 } else if n < 4000 { 10 } else { 5 };
        let t_live_g = bench_ms(if n > 5000 { 2 } else { g_reps }, || { black_box(live_gate_init_rust(&wl.preds, &wl.val_def, &wl.val_w, &wl.use_off, &wl.use_blk)); });
        let t_match_g = bench_ms(g_reps, || {
            mt.fill(0); me2.fill(0);
            black_box(matched_live_gate_init(&wl.pred_off, &wl.pred_dst, &wl.val_def, &wl.val_w, &wl.use_off, &wl.use_blk, &mut seen_t, &mut seen_e, &mut st, &mut mt, &mut me2, &mut pb, &mut pv));
        });
        let t_blood_g = bench_ms(g_reps, || {
            bt.fill(0); be2.fill(0);
            black_box(spirv_opt::live_gate_init(&wl.pred_off, &wl.pred_dst, &wl.val_def, &wl.val_w, &wl.use_off, &wl.use_blk, &mut gsc, &mut bt, &mut be2, &mut pb, &mut pv));
        });
        println!("  live_gate_init:     live={t_live_g:>7.3} ms  matched={t_match_g:>7.3} ms  blood={t_blood_g:>7.3} ms  (vs live {:.2}x, vs matched {:.2}x)  pairs={bp}",
            t_live_g / t_blood_g, t_match_g / t_blood_g);
    }
}
