mod ref_impl;
//! Live Rust vs Matched-Algorithm Safe Rust vs Blood (`blood/kernels/spirv_opt_v2.blood`)
//! on real dumped GTA VI `reg_opt` input SPIR-V modules.
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::{HashMap, HashSet, VecDeque};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use victory_blood::spirv_opt_v2::{self, RegOptScratch};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

const OP_FUNCTION: u32 = Op::Function as u32;
const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
const OP_LABEL: u32 = Op::Label as u32;
const OP_BRANCH: u32 = Op::Branch as u32;
const OP_BRANCH_CONDITIONAL: u32 = Op::BranchConditional as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const SC_FUNCTION: u32 = 7;
const TOP: u32 = u32::MAX;
const BOT: u32 = 0;
const NONE: u32 = u32::MAX;

static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOC_N: AtomicU64 = AtomicU64::new(0);
static ALLOC_B: AtomicU64 = AtomicU64::new(0);

struct CountingAlloc;
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            ALLOC_N.fetch_add(1, Ordering::Relaxed);
            ALLOC_B.fetch_add(l.size() as u64, Ordering::Relaxed);
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            ALLOC_N.fetch_add(1, Ordering::Relaxed);
            ALLOC_B.fetch_add(l.size() as u64, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, ns: usize) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            ALLOC_N.fetch_add(1, Ordering::Relaxed);
            ALLOC_B.fetch_add(ns as u64, Ordering::Relaxed);
        }
        unsafe { System.realloc(p, l, ns) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[derive(Clone, Copy)]
pub struct Span { pub start: usize, pub words: usize, pub op: u32 }

pub struct Workload {
    pub name: String,
    pub words: Vec<u32>,
    pub spans: Vec<Span>,
    pub blocks: Vec<(usize, usize)>,
    pub label_to_blk: HashMap<u32, usize>,
    pub var_dense: HashMap<u32, usize>,
    pub nv: usize,
    pub bound: usize,
    pub def_blk: Vec<u32>,
    pub succ_off: Vec<u32>,
    pub succ_dst: Vec<u32>,
    pub pred_off: Vec<u32>,
    pub pred_dst: Vec<u32>,
    pub var_blk_off: Vec<u32>,
    pub evt_blk: Vec<u32>,
    pub evt_kill: Vec<u8>,
    pub evt_gen: Vec<u32>,
    pub var_q_off: Vec<u32>,
    pub q_blk: Vec<u32>,
    pub blk_evt_off: Vec<u32>,
    pub evt_kind_var: Vec<u32>,
    pub evt_inst: Vec<u32>,
}

fn load_workload(path: &std::path::Path) -> Option<Workload> {
    let bytes = std::fs::read(path).ok()?;
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let bound = (words[3] as usize).max(1) + 1;
    let mut spans = Vec::with_capacity(words.len() / 3);
    let mut p = 5usize;
    while p < words.len() {
        let wc = (words[p] >> 16) as usize;
        if wc == 0 || p + wc > words.len() { return None; }
        spans.push(Span { start: p, words: wc, op: words[p] & 0xffff });
        p += wc;
    }
    let mut best = (0usize, 0usize, 0usize);
    let mut open = None;
    for (idx, sp) in spans.iter().enumerate() {
        if sp.op == OP_FUNCTION { open = Some(idx); }
        else if sp.op == OP_FUNCTION_END && let Some(fs) = open.take() {
            let nb = spans[fs..idx].iter().filter(|s| s.op == OP_LABEL).count();
            if nb > best.2 { best = (fs, idx, nb); }
        }
    }
    let (fs, fe, _) = best;
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut label_to_blk: HashMap<u32, usize> = HashMap::new();
    let mut is_fn_var = vec![false; bound];
    for sp in &spans[fs..=fe] {
        let ops = &words[sp.start + 1..sp.start + sp.words];
        if sp.op == OP_VARIABLE && ops.len() >= 3 && ops[2] == SC_FUNCTION && (ops[1] as usize) < bound {
            is_fn_var[ops[1] as usize] = true;
        }
    }
    let mut var_dense: HashMap<u32, usize> = HashMap::new();
    let mut nv = 0usize;
    for idx in fs + 1..fe {
        let sp = spans[idx];
        if sp.op == OP_LABEL {
            if let Some(last) = blocks.last_mut() { last.1 = idx; }
            label_to_blk.insert(words[sp.start + 1], blocks.len());
            blocks.push((idx + 1, fe));
        } else if matches!(sp.op, OP_LOAD | OP_STORE) {
            let ptr = if sp.op == OP_LOAD { words[sp.start + 3] } else { words[sp.start + 1] };
            if (ptr as usize) < bound && is_fn_var[ptr as usize] && !var_dense.contains_key(&ptr) {
                var_dense.insert(ptr, nv);
                nv += 1;
            }
        }
    }
    let nb = blocks.len();
    let mut succs = vec![Vec::new(); nb];
    let mut preds = vec![Vec::new(); nb];
    for (b, &(bs, be)) in blocks.iter().enumerate() {
        if bs >= be { continue; }
        let sp = spans[be - 1];
        let ops = &words[sp.start + 1..sp.start + sp.words];
        let mut add = |tgt: u32| {
            if let Some(&t) = label_to_blk.get(&tgt) { succs[b].push(t); preds[t].push(b); }
        };
        if sp.op == OP_BRANCH && !ops.is_empty() { add(ops[0]); }
        else if sp.op == OP_BRANCH_CONDITIONAL && ops.len() >= 3 { add(ops[1]); add(ops[2]); }
    }
    let mut succ_off = Vec::with_capacity(nb + 1);
    let mut succ_dst = Vec::new();
    for ss in &succs { succ_off.push(succ_dst.len() as u32); for &s in ss { succ_dst.push(s as u32); } }
    succ_off.push(succ_dst.len() as u32);
    let mut pred_off = Vec::with_capacity(nb + 1);
    let mut pred_dst = Vec::new();
    for ps in &preds { pred_off.push(pred_dst.len() as u32); for &p in ps { pred_dst.push(p as u32); } }
    pred_off.push(pred_dst.len() as u32);

    // Precompute CSR events for sparse forward + chunked dead_stores.
    let mut reach = vec![false; nb];
    let mut q = VecDeque::new();
    reach[0] = true; q.push_back(0usize);
    while let Some(u) = q.pop_front() {
        for &v in &succs[u] { if !reach[v] { reach[v] = true; q.push_back(v); } }
    }
    let mut def_blk = vec![NONE; bound];
    let mut var_evts: Vec<Vec<(u32, u8, u32)>> = vec![Vec::new(); nv];
    let mut var_qs: Vec<Vec<u32>> = vec![Vec::new(); nv];
    let mut blk_evt_off = Vec::with_capacity(nb + 1);
    let mut evt_kind_var = Vec::new();
    let mut evt_inst = Vec::new();
    let mut blk_touch: Vec<(usize, bool, u32)> = Vec::new();
    for (bi, &(bs, be)) in blocks.iter().enumerate() {
        blk_evt_off.push(evt_kind_var.len() as u32);
        blk_touch.clear();
        for idx in bs..be {
            let sp = spans[idx];
            let ops = &words[sp.start + 1..sp.start + sp.words];
            if reach[bi] && let Some(Some(di)) = defined_id_index(sp.op as u16) && let Some(&id) = ops.get(di) && (id as usize) < bound {
                def_blk[id as usize] = bi as u32;
            }
            if sp.op == OP_STORE && ops.len() >= 2 && let Some(&k) = var_dense.get(&ops[0]) {
                evt_kind_var.push(0x8000_0000 | k as u32);
                evt_inst.push(idx as u32);
                if reach[bi] {
                    if let Some(e) = blk_touch.iter_mut().find(|e| e.0 == k) { e.1 = true; e.2 = ops[1]; }
                    else { blk_touch.push((k, true, ops[1])); }
                }
            } else if sp.op == OP_LOAD && ops.len() >= 3 && let Some(&k) = var_dense.get(&ops[2]) {
                evt_kind_var.push(k as u32);
                evt_inst.push(idx as u32);
                if reach[bi] {
                    if var_qs[k].last() != Some(&(bi as u32)) { var_qs[k].push(bi as u32); }
                    if let Some(e) = blk_touch.iter_mut().find(|e| e.0 == k) {
                        if !e.1 && e.2 == 0 { e.2 = ops[1]; }
                    } else { blk_touch.push((k, false, ops[1])); }
                }
            }
        }
        for (k, kill, gv) in &blk_touch {
            var_evts[*k].push((bi as u32, u8::from(*kill), *gv));
        }
    }
    blk_evt_off.push(evt_kind_var.len() as u32);
    let mut var_blk_off = Vec::with_capacity(nv + 1);
    let (mut evt_blk, mut evt_kill, mut evt_gen) = (Vec::new(), Vec::new(), Vec::new());
    for es in var_evts {
        var_blk_off.push(evt_blk.len() as u32);
        for (b, k, g) in es { evt_blk.push(b); evt_kill.push(k); evt_gen.push(g); }
    }
    var_blk_off.push(evt_blk.len() as u32);
    let mut var_q_off = Vec::with_capacity(nv + 1);
    let mut q_blk = Vec::new();
    for qs in var_qs {
        var_q_off.push(q_blk.len() as u32);
        q_blk.extend(qs);
    }
    var_q_off.push(q_blk.len() as u32);
    Some(Workload {
        name: path.file_name()?.to_string_lossy().into_owned(),
        words, spans, blocks, label_to_blk, var_dense, nv, bound, def_blk,
        succ_off, succ_dst, pred_off, pred_dst,
        var_blk_off, evt_blk, evt_kill, evt_gen, var_q_off, q_blk,
        blk_evt_off, evt_kind_var, evt_inst,
    })
}

use ref_impl::{live_rust_dead_stores, live_rust_forward, matched_rust_dead_stores, matched_rust_forward};
            while qc > 0 {
                let u = queue[qh] as usize; qh = (qh + 1) % nb; qc -= 1;
                in_q[u] = 0;
                let inv = compute_in(u, out_tag, state_out, epoch);
                let utag = blk_tag[u];
                let outv = if inv == BOT && (utag & !3) == ebase && (utag & 2) != 0 { blk_gen_val[u] } else { inv };
                if outv != state_out[u] {
                    state_out[u] = outv;
                    for &s in &wl.succ_dst[wl.succ_off[u] as usize..wl.succ_off[u + 1] as usize] {
                        let s = s as usize;
                        if vis_tag[s] == epoch && in_q[s] != epoch {
                            in_q[s] = epoch; queue[qt] = s as u32; qt = (qt + 1) % nb; qc += 1;
                        }
                    }
                }
            }
        }
        for qi in qs..qe {
            let qb = wl.q_blk[qi] as usize;
            if qb > 0 && rpo_pos[qb] != NONE { q_out[qi] = compute_in(qb, out_tag, state_out, epoch); }
        }
    }
}

fn measure<T>(iters: usize, mut f: impl FnMut() -> T) -> (f64, u64, u64) {
    black_box(f());
    ALLOC_N.store(0, Ordering::Relaxed);
    ALLOC_B.store(0, Ordering::Relaxed);
    TRACK.store(true, Ordering::Relaxed);
    let t0 = Instant::now();
    for _ in 0..iters { black_box(f()); }
    let dt = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
    TRACK.store(false, Ordering::Relaxed);
    (dt, ALLOC_N.load(Ordering::Relaxed) / iters as u64, ALLOC_B.load(Ordering::Relaxed) / iters as u64)
}

fn main() {
    let dir = std::env::var("REG_OPT_SPV_DIR").unwrap_or_else(|_| {
        "/home/desu/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/c9a32baf-83d0-4f88-985e-7669ab5cf52b/scratch/reg_opt_spv".to_owned()
    });
    let mut paths: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    paths.sort();
    for p in paths {
        let wl = load_workload(&p).expect("load");
        let nb = wl.blocks.len();
        let (rq, ridom, rrpo) = live_rust_forward(&wl);
        let rds = live_rust_dead_stores(&wl);
        let mut sc = RegOptScratch::default();
        let (mut rpo, mut rpo_pos, mut idom, mut tin, mut tout) = (vec![0u32; nb], vec![0u32; nb], vec![0u32; nb], vec![0u32; nb], vec![0u32; nb]);
        let rpo_len = spirv_opt_v2::reg_opt_dom(&wl.succ_off, &wl.succ_dst, &wl.pred_off, &wl.pred_dst, &mut sc, &mut rpo, &mut rpo_pos, &mut idom, &mut tin, &mut tout).unwrap();
        assert_eq!(&rpo[..rpo_len], &rrpo[..]);
        for b in 0..nb { assert_eq!(idom[b], if ridom[b] == usize::MAX { NONE } else { ridom[b] as u32 }); }
        let mut bq = vec![0u32; wl.q_blk.len()];
        assert!(spirv_opt_v2::reg_opt_forward(&wl.pred_off, &wl.pred_dst, &wl.succ_off, &wl.succ_dst, &rpo, rpo_len, &rpo_pos, &tin, &tout, &wl.def_blk, &wl.var_blk_off, &wl.evt_blk, &wl.evt_kill, &wl.evt_gen, &wl.var_q_off, &wl.q_blk, &mut bq, &mut sc));
        assert_eq!(bq, rq, "forward mismatch on {}", wl.name);
        let (mut mq, mut bt, mut bg, mut so, mut ot, mut vt, mut iq, mut wk, mut qu) = (
            vec![0u32; wl.q_blk.len()], vec![0u32; nb], vec![0u32; nb], vec![0u32; nb], vec![0u32; nb], vec![0u32; nb], vec![0u32; nb], vec![0u32; nb], vec![0u32; nb],
        );
        matched_rust_forward(&wl, &rpo, rpo_len, &rpo_pos, &tin, &tout, &mut mq, &mut bt, &mut bg, &mut so, &mut ot, &mut vt, &mut iq, &mut wk, &mut qu);
        assert_eq!(mq, rq, "matched mismatch on {}", wl.name);
        let mut bds = vec![0u32; wl.evt_inst.len()];
        let nds = spirv_opt_v2::reg_opt_dead_stores(&wl.succ_off, &wl.succ_dst, &wl.blk_evt_off, &wl.evt_kind_var, &wl.evt_inst, wl.nv as u32, &mut sc, &mut bds).unwrap();
        let bset: HashSet<u32> = bds[..nds].iter().copied().collect();
        let rset: HashSet<u32> = rds.iter().copied().collect();
        assert_eq!(bset, rset, "dead_stores mismatch on {}", wl.name);

        let wlen = wl.nv.div_ceil(64);
        let (mut mgen, mut mkill, mut mlive, mut mtmp, mut mds) = (
            vec![0u64; nb * wlen], vec![0u64; nb * wlen], vec![0u64; nb * wlen], vec![0u64; wlen], vec![0u32; wl.evt_inst.len()],
        );
        let mnds = matched_rust_dead_stores(&wl, &mut mgen, &mut mkill, &mut mlive, &mut mtmp, &mut mds);
        assert_eq!(mds[..mnds].iter().copied().collect::<HashSet<_>>(), rset, "matched dead_stores mismatch");

        let iters = if nb > 10_000 { 5 } else { 30 };
        let (lt, la, lb) = measure(if nb > 10_000 { 2 } else { 5 }, || live_rust_forward(&wl));
        let (mt, ma, mb) = measure(iters, || matched_rust_forward(&wl, &rpo, rpo_len, &rpo_pos, &tin, &tout, &mut mq, &mut bt, &mut bg, &mut so, &mut ot, &mut vt, &mut iq, &mut wk, &mut qu));
        let (b_t, ba, bb) = measure(iters, || spirv_opt_v2::reg_opt_forward(&wl.pred_off, &wl.pred_dst, &wl.succ_off, &wl.succ_dst, &rpo, rpo_len, &rpo_pos, &tin, &tout, &wl.def_blk, &wl.var_blk_off, &wl.evt_blk, &wl.evt_kill, &wl.evt_gen, &wl.var_q_off, &wl.q_blk, &mut bq, &mut sc));
        let (rds_t, rds_a, rds_b) = measure(if nb > 10_000 { 3 } else { 15 }, || live_rust_dead_stores(&wl));
        let (mds_t, mds_a, mds_b) = measure(iters, || matched_rust_dead_stores(&wl, &mut mgen, &mut mkill, &mut mlive, &mut mtmp, &mut mds));
        let (bds_t, bds_a, bds_b) = measure(iters, || spirv_opt_v2::reg_opt_dead_stores(&wl.succ_off, &wl.succ_dst, &wl.blk_evt_off, &wl.evt_kind_var, &wl.evt_inst, wl.nv as u32, &mut sc, &mut bds));
        println!(
            "{:<28} nb={nb:5} nv={:4} | FWD live={lt:7.2}ms({la}a/{:.1}M) match={mt:7.2}ms({ma}a/{:.1}M) blood={b_t:6.2}ms({ba}a/{:.1}M) [{:.1}x/{:.2}x] | DSE live={rds_t:5.2}ms({rds_a}a/{:.1}M) match={mds_t:5.2}ms({mds_a}a/{:.1}M) blood={bds_t:5.2}ms({bds_a}a/{:.1}M) [{:.1}x/{:.2}x]",
            wl.name, wl.nv, lb as f64 / 1048576.0, mb as f64 / 1048576.0, bb as f64 / 1048576.0, lt / b_t, mt / b_t, rds_b as f64 / 1048576.0, mds_b as f64 / 1048576.0, bds_b as f64 / 1048576.0, rds_t / bds_t, mds_t / bds_t
        );
    }
}
