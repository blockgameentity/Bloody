use super::{BOT, NONE, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LOAD, OP_STORE, TOP, Workload};
use victory_spirv::opt::defined_id_index;

pub fn live_rust_forward(wl: &Workload) -> (Vec<u32>, Vec<usize>, Vec<u32>) {
    let nb = wl.blocks.len();
    let nv = wl.nv;
    let mut succ = vec![Vec::new(); nb];
    let mut preds = vec![Vec::new(); nb];
    for (b, &(bs, be)) in wl.blocks.iter().enumerate() {
        if bs >= be { continue; }
        let sp = wl.spans[be - 1];
        let ops = &wl.words[sp.start + 1..sp.start + sp.words];
        if sp.op == OP_BRANCH && !ops.is_empty() {
            if let Some(&t) = wl.label_to_blk.get(&ops[0]) { succ[b].push(t); preds[t].push(b); }
        } else if sp.op == OP_BRANCH_CONDITIONAL && ops.len() >= 3 {
            for &tgt in &[ops[1], ops[2]] {
                if let Some(&t) = wl.label_to_blk.get(&tgt) { succ[b].push(t); preds[t].push(b); }
            }
        }
    }
    let mut vis = vec![false; nb];
    let mut post = Vec::with_capacity(nb);
    let mut stack = vec![(0usize, 0usize)];
    while let Some((u, ci)) = stack.last_mut() {
        let node = *u;
        if *ci == 0 { if vis[node] { stack.pop(); continue; } vis[node] = true; }
        if *ci < succ[node].len() { let nxt = succ[node][*ci]; *ci += 1; if !vis[nxt] { stack.push((nxt, 0)); } }
        else { post.push(node); stack.pop(); }
    }
    post.reverse();
    let mut rpo_pos = vec![usize::MAX; nb];
    for (pos, &b) in post.iter().enumerate() { rpo_pos[b] = pos; }
    let mut idom = vec![usize::MAX; nb];
    idom[0] = 0;
    let mut chg = true;
    while chg {
        chg = false;
        for &b in post.iter().skip(1) {
            let mut new_i = usize::MAX;
            for &p in &preds[b] {
                if idom[p] == usize::MAX { continue; }
                new_i = if new_i == usize::MAX { p } else {
                    let (mut b1, mut b2) = (p, new_i);
                    while b1 != b2 {
                        while rpo_pos[b1] > rpo_pos[b2] { b1 = idom[b1]; }
                        while rpo_pos[b2] > rpo_pos[b1] { b2 = idom[b2]; }
                    }
                    b1
                };
            }
            if new_i != usize::MAX && idom[b] != new_i { idom[b] = new_i; chg = true; }
        }
    }
    let dom = |a: usize, mut b: usize| -> bool {
        if idom[b] == usize::MAX { return false; }
        while b != a { if b == 0 || idom[b] == usize::MAX { return false; } b = idom[b]; }
        true
    };
    let mut def_blk = vec![usize::MAX; wl.bound];
    let mut blk_kill = vec![false; nb * nv];
    let mut blk_gen = vec![0u32; nb * nv];
    for (bi, &(bs, be)) in wl.blocks.iter().enumerate() {
        if rpo_pos[bi] == usize::MAX { continue; }
        for idx in bs..be {
            let sp = wl.spans[idx];
            let ops = &wl.words[sp.start + 1..sp.start + sp.words];
            if let Some(Some(di)) = defined_id_index(sp.op as u16) && let Some(&id) = ops.get(di) && (id as usize) < wl.bound {
                def_blk[id as usize] = bi;
            }
            if sp.op == OP_STORE && ops.len() >= 2 && let Some(&k) = wl.var_dense.get(&ops[0]) {
                blk_kill[bi * nv + k] = true; blk_gen[bi * nv + k] = ops[1];
            } else if sp.op == OP_LOAD
                && ops.len() >= 3
                && let Some(&k) = wl.var_dense.get(&ops[2])
                && !blk_kill[bi * nv + k]
                && blk_gen[bi * nv + k] == 0
            {
                blk_gen[bi * nv + k] = ops[1];
            }
        }
    }
    let mut state_out = vec![TOP; nb * nv];
    let mut visited = vec![false; nb];
    let mut cur = vec![0u32; nv];
    chg = true;
    while chg {
        chg = false;
        for &b in &post {
            if b == 0 { cur.fill(BOT); } else {
                cur.fill(TOP);
                for &p in &preds[b] {
                    if !visited[p] { continue; }
                    let poff = p * nv;
                    for k in 0..nv {
                        let pv = state_out[poff + k];
                        if pv == BOT { cur[k] = BOT; } else if cur[k] == TOP { cur[k] = pv; } else if cur[k] != pv { cur[k] = BOT; }
                    }
                }
                for v in cur.iter_mut() {
                    if *v == TOP { *v = BOT; } else if *v != BOT {
                        let db = def_blk.get(*v as usize).copied().unwrap_or(usize::MAX);
                        if db != usize::MAX && (db == b || !dom(db, b)) { *v = BOT; }
                    }
                }
            }
            let off = b * nv;
            for k in 0..nv {
                if blk_kill[off + k] || (cur[k] == BOT && blk_gen[off + k] != 0) {
                    cur[k] = blk_gen[off + k];
                }
            }
            if !visited[b] || state_out[off..off + nv] != cur[..] {
                state_out[off..off + nv].copy_from_slice(&cur);
                visited[b] = true;
                chg = true;
            }
        }
    }
    let mut q_out = vec![0u32; wl.q_blk.len()];
    for k in 0..nv {
        for qi in wl.var_q_off[k] as usize..wl.var_q_off[k + 1] as usize {
            let b = wl.q_blk[qi] as usize;
            if b == 0 { continue; }
            let mut v = TOP;
            for &p in &preds[b] {
                if !visited[p] { continue; }
                let pv = state_out[p * nv + k];
                if pv == BOT { v = BOT; break; } else if v == TOP { v = pv; } else if v != pv { v = BOT; break; }
            }
            if v == TOP || v == BOT { v = BOT; } else {
                let db = def_blk[v as usize];
                if db != usize::MAX && (db == b || !dom(db, b)) { v = BOT; }
            }
            q_out[qi] = v;
        }
    }
    (q_out, idom, post.into_iter().map(|x| x as u32).collect())
}

pub fn live_rust_dead_stores(wl: &Workload) -> Vec<u32> {
    let nb = wl.blocks.len();
    let wlen = wl.nv.div_ceil(64);
    let mut gen_live = vec![0u64; nb * wlen];
    let mut kill = vec![0u64; nb * wlen];
    for b in 0..nb {
        for &kv in &wl.evt_kind_var[wl.blk_evt_off[b] as usize..wl.blk_evt_off[b + 1] as usize] {
            let d = (kv & 0x7fff_ffff) as usize;
            let (w, m) = (d / 64, 1u64 << (d % 64));
            if kv & 0x8000_0000 != 0 { kill[b * wlen + w] |= m; }
            else if kill[b * wlen + w] & m == 0 { gen_live[b * wlen + w] |= m; }
        }
    }
    let mut live_in = vec![0u64; nb * wlen];
    let mut chg = true;
    while chg {
        chg = false;
        for b in (0..nb).rev() {
            for w in 0..wlen {
                let mut out_w = 0u64;
                for &s in &wl.succ_dst[wl.succ_off[b] as usize..wl.succ_off[b + 1] as usize] {
                    out_w |= live_in[s as usize * wlen + w];
                }
                let v = gen_live[b * wlen + w] | (out_w & !kill[b * wlen + w]);
                if v != live_in[b * wlen + w] { live_in[b * wlen + w] = v; chg = true; }
            }
        }
    }
    let mut out = Vec::new();
    let mut live = vec![0u64; wlen];
    for b in 0..nb {
        live.fill(0);
        for &s in &wl.succ_dst[wl.succ_off[b] as usize..wl.succ_off[b + 1] as usize] {
            for w in 0..wlen { live[w] |= live_in[s as usize * wlen + w]; }
        }
        for ei in (wl.blk_evt_off[b] as usize..wl.blk_evt_off[b + 1] as usize).rev() {
            let kv = wl.evt_kind_var[ei];
            let d = (kv & 0x7fff_ffff) as usize;
            if kv & 0x8000_0000 != 0 {
                if (live[d / 64] >> (d % 64)) & 1 == 0 { out.push(wl.evt_inst[ei]); }
                else { live[d / 64] &= !(1u64 << (d % 64)); }
            } else { live[d / 64] |= 1u64 << (d % 64); }
        }
    }
    out
}

pub fn matched_rust_dead_stores(
    wl: &Workload, gen_b: &mut [u64], kill_b: &mut [u64], live_b: &mut [u64], live_tmp: &mut [u64], out_dead: &mut [u32],
) -> usize {
    let nb = wl.blocks.len();
    let wlen = wl.nv.div_ceil(64);
    let need = nb * wlen;
    gen_b[..need].fill(0); kill_b[..need].fill(0); live_b[..need].fill(0);
    for b in 0..nb {
        let base = b * wlen;
        for &kv in &wl.evt_kind_var[wl.blk_evt_off[b] as usize..wl.blk_evt_off[b + 1] as usize] {
            let d = (kv & 0x7fff_ffff) as usize;
            let (w, bit) = (d >> 6, 1u64 << (d & 63));
            if kv & 0x8000_0000 != 0 { kill_b[base + w] |= bit; }
            else if kill_b[base + w] & bit == 0 { gen_b[base + w] |= bit; }
        }
    }
    let mut chg = true;
    while chg {
        chg = false;
        for b in (0..nb).rev() {
            let (ss, se) = (wl.succ_off[b] as usize, wl.succ_off[b + 1] as usize);
            let base = b * wlen;
            match se - ss {
                0 => {
                    for w in 0..wlen {
                        let gv = gen_b[base + w];
                        if gv != live_b[base + w] { live_b[base + w] = gv; chg = true; }
                    }
                }
                1 => {
                    let s0 = wl.succ_dst[ss] as usize * wlen;
                    for w in 0..wlen {
                        let v = gen_b[base + w] | (live_b[s0 + w] & !kill_b[base + w]);
                        if v != live_b[base + w] { live_b[base + w] = v; chg = true; }
                    }
                }
                2 => {
                    let s0 = wl.succ_dst[ss] as usize * wlen;
                    let s1 = wl.succ_dst[ss + 1] as usize * wlen;
                    for w in 0..wlen {
                        let v = gen_b[base + w] | ((live_b[s0 + w] | live_b[s1 + w]) & !kill_b[base + w]);
                        if v != live_b[base + w] { live_b[base + w] = v; chg = true; }
                    }
                }
                _ => {
                    live_tmp[..wlen].fill(0);
                    for &s in &wl.succ_dst[ss..se] {
                        let sb = s as usize * wlen;
                        for w in 0..wlen { live_tmp[w] |= live_b[sb + w]; }
                    }
                    for w in 0..wlen {
                        let v = gen_b[base + w] | (live_tmp[w] & !kill_b[base + w]);
                        if v != live_b[base + w] { live_b[base + w] = v; chg = true; }
                    }
                }
            }
        }
    }
    let mut dn = 0usize;
    for b in 0..nb {
        let (es, ee) = (wl.blk_evt_off[b] as usize, wl.blk_evt_off[b + 1] as usize);
        if es >= ee { continue; }
        live_tmp[..wlen].fill(0);
        for &s in &wl.succ_dst[wl.succ_off[b] as usize..wl.succ_off[b + 1] as usize] {
            let sb = s as usize * wlen;
            for w in 0..wlen { live_tmp[w] |= live_b[sb + w]; }
        }
        for ei in (es..ee).rev() {
            let kv = wl.evt_kind_var[ei];
            let d = (kv & 0x7fff_ffff) as usize;
            let (w, bit) = (d >> 6, 1u64 << (d & 63));
            if kv & 0x8000_0000 != 0 {
                if live_tmp[w] & bit == 0 { out_dead[dn] = wl.evt_inst[ei]; dn += 1; }
                else { live_tmp[w] &= !bit; }
            } else { live_tmp[w] |= bit; }
        }
    }
    dn
}

#[allow(clippy::too_many_arguments)] // mirrors Blood forward solver scratch buffers
pub fn matched_rust_forward(
    wl: &Workload, rpo: &[u32], rpo_len: usize, rpo_pos: &[u32], tin: &[u32], tout: &[u32], q_out: &mut [u32],
    blk_tag: &mut [u32], blk_gen_val: &mut [u32], state_out: &mut [u32], out_tag: &mut [u32],
    vis_tag: &mut [u32], in_q: &mut [u32], work: &mut [u32], queue: &mut [u32],
) {
    let nb = rpo_pos.len();
    blk_tag.fill(0); out_tag.fill(0); vis_tag.fill(0); in_q.fill(0);
    let dom = |db: u32, b: u32| db == NONE || (db != b && tin[db as usize] <= tin[b as usize] && tout[b as usize] <= tout[db as usize]);
    let compute_in = |u: usize, out_tag: &[u32], state_out: &[u32], epoch: u32| -> u32 {
        if u == 0 { return BOT; }
        let mut cur = TOP;
        for &p in &wl.pred_dst[wl.pred_off[u] as usize..wl.pred_off[u + 1] as usize] {
            let p = p as usize;
            if out_tag[p] == epoch {
                let pv = state_out[p];
                if pv == BOT { return BOT; }
                else if cur == TOP { cur = pv; }
                else if cur != pv { return BOT; }
            }
        }
        if cur == TOP || cur == BOT { return BOT; }
        let db = wl.def_blk[cur as usize];
        if db != NONE && !dom(db, u as u32) { BOT } else { cur }
    };
    let mut epoch = 0u32;
    for k in 0..wl.nv {
        let (qs, qe) = (wl.var_q_off[k] as usize, wl.var_q_off[k + 1] as usize);
        if qs == qe { continue; }
        let (es, ee) = (wl.var_blk_off[k] as usize, wl.var_blk_off[k + 1] as usize);
        if es == ee { q_out[qs..qe].fill(BOT); continue; }
        epoch += 1;
        let ebase = epoch << 2;
        for ei in es..ee {
            let eb = wl.evt_blk[ei] as usize;
            let gv = wl.evt_gen[ei];
            blk_tag[eb] = ebase | u32::from(wl.evt_kill[ei] != 0) | (u32::from(gv != 0) << 1);
            blk_gen_val[eb] = gv;
        }
        let (mut wn, mut hit_zero, mut kill_hits, mut kill_id, mut kill_val, mut gen_in_work) = (0usize, false, 0u32, 0usize, 0u32, false);
        let push_pred = |p: usize, wn: &mut usize, hit_zero: &mut bool, kill_hits: &mut u32, kill_id: &mut usize, kill_val: &mut u32, gen_in_work: &mut bool, state_out: &mut [u32], out_tag: &mut [u32], vis_tag: &mut [u32], work: &mut [u32]| {
            if rpo_pos[p] == NONE { return; }
            let ptag = blk_tag[p];
            if (ptag & !3) == ebase && (ptag & 1) != 0 {
                let kv = blk_gen_val[p];
                state_out[p] = kv; out_tag[p] = epoch;
                if *kill_hits == 0 { *kill_hits = 1; *kill_id = p; *kill_val = kv; }
                else if p != *kill_id { *kill_hits = 2; }
            } else if p == 0 {
                let ztag = blk_tag[0];
                state_out[0] = if (ztag & !3) == ebase && (ztag & 2) != 0 { blk_gen_val[0] } else { BOT };
                out_tag[0] = epoch; *hit_zero = true;
            } else if vis_tag[p] != epoch {
                vis_tag[p] = epoch;
                if (ptag & !3) == ebase && (ptag & 2) != 0 { *gen_in_work = true; }
                work[*wn] = p as u32; *wn += 1;
            }
        };
        for qi in qs..qe {
            let qb = wl.q_blk[qi] as usize;
            q_out[qi] = BOT;
            if qb > 0 && rpo_pos[qb] != NONE {
                for &p in &wl.pred_dst[wl.pred_off[qb] as usize..wl.pred_off[qb + 1] as usize] {
                    push_pred(p as usize, &mut wn, &mut hit_zero, &mut kill_hits, &mut kill_id, &mut kill_val, &mut gen_in_work, state_out, out_tag, vis_tag, work);
                }
            }
        }
        let mut wi = 0;
        while wi < wn {
            let u = work[wi] as usize; wi += 1;
            for &p in &wl.pred_dst[wl.pred_off[u] as usize..wl.pred_off[u + 1] as usize] {
                push_pred(p as usize, &mut wn, &mut hit_zero, &mut kill_hits, &mut kill_id, &mut kill_val, &mut gen_in_work, state_out, out_tag, vis_tag, work);
            }
        }
        if !hit_zero && kill_hits == 1 && !gen_in_work {
            if kill_val != BOT {
                let db = wl.def_blk[kill_val as usize];
                for qi in qs..qe {
                    let qb = wl.q_blk[qi];
                    if qb > 0 && rpo_pos[qb as usize] != NONE && dom(db, qb) { q_out[qi] = kill_val; }
                }
            }
            continue;
        }
        if wn > 0 {
            let (mut qh, mut qt, mut qc) = (0usize, 0usize, 0usize);
            let sweep_one = |u: usize, state_out: &mut [u32], out_tag: &mut [u32], in_q: &mut [u32], queue: &mut [u32], qt: &mut usize, qc: &mut usize| {
                let inv = compute_in(u, out_tag, state_out, epoch);
                let utag = blk_tag[u];
                let outv = if inv == BOT && (utag & !3) == ebase && (utag & 2) != 0 { blk_gen_val[u] } else { inv };
                state_out[u] = outv; out_tag[u] = epoch;
                for &s in &wl.succ_dst[wl.succ_off[u] as usize..wl.succ_off[u + 1] as usize] {
                    let s = s as usize;
                    if vis_tag[s] == epoch && out_tag[s] == epoch && in_q[s] != epoch {
                        in_q[s] = epoch; queue[*qt] = s as u32; *qt = (*qt + 1) % nb; *qc += 1;
                    }
                }
            };
            if wn * 4 <= rpo_len {
                work[..wn].sort_unstable_by_key(|&u| rpo_pos[u as usize]);
                for &w in &work[..wn] { sweep_one(w as usize, state_out, out_tag, in_q, queue, &mut qt, &mut qc); }
            } else {
                for &u in &rpo[..rpo_len] {
                    if vis_tag[u as usize] == epoch { sweep_one(u as usize, state_out, out_tag, in_q, queue, &mut qt, &mut qc); }
                }
            }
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
