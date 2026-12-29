//! Live-style (HashMap/HashSet) and Matched Safe Flat Rust reference implementations
//! for `crates/victory-blood/benches/spirv_opt_v5/main.rs`.

use std::collections::{HashMap, HashSet, VecDeque};

use victory_blood::spirv_opt_v5::MeshLcaScratch;

pub const NONE: u32 = u32::MAX;

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn resolve(alias: &[u32], mut id: u32) -> u32 {
    for _ in 0..64 {
        let Some(&n) = alias.get(id as usize) else { break };
        if n == id || n == NONE { break; }
        id = n;
    }
    id
}

#[inline(always)]
fn is_lit(mode: u8, pos: usize) -> bool {
    match mode { 1 => pos == 1, 2 => pos >= 1, 3 => pos >= 2, _ => false }
}

#[inline(always)]
pub fn contains(ss: &[u32], se: &[u32], a: u32, b: u32) -> bool {
    let (au, bu) = (a as usize, b as usize);
    if au >= ss.len() || bu >= ss.len() || au >= se.len() { return false; }
    let (sa, ea, sb) = (ss[au], se[au], ss[bu]);
    sa != NONE && sb >= sa && sb < ea
}

#[inline(always)]
fn lca_rs(idom: &[u32], ss: &[u32], se: &[u32], mut a: u32, b: u32) -> u32 {
    for _ in 0..=idom.len() {
        if a == b || contains(ss, se, a, b) { return a; }
        let Some(&p) = idom.get(a as usize) else { return 0 };
        if p == NONE || p == a { return 0; }
        a = p;
    }
    a
}

// ── 1. lca_groups: Live HashMap vs Matched Flat Rust ─────────────────────────

#[derive(Clone, PartialEq, Eq, Hash)]
struct ExprKey { op: u32, ty: u32, dec: u8, args: Vec<u32> }

#[allow(clippy::too_many_arguments)]
pub fn live_lca_groups(
    ni: usize, nb: usize,
    op: &[u32], ty: &[u32], dec: &[u8], flags: &[u8], blk: &[u32], pos: &[u32],
    aoff: &[u32], args: &[u32], alias: &[u32], idom: &[u32], ss: &[u32], se: &[u32],
    nest_id: &[u32],
) -> (usize, Vec<u32>, Vec<u32>) {
    let mut groups: HashMap<ExprKey, Vec<(usize, u32, usize)>> = HashMap::new();
    for i in 0..ni {
        let fl = flags[i];
        if (fl & 1) == 0 { continue; }
        let bi = blk[i] as usize;
        if bi >= nb || idom[bi] == NONE { continue; }
        let (s, e) = (aoff[i] as usize, aoff[i + 1] as usize);
        let lm = (fl >> 2) & 3;
        let mut cargs: Vec<u32> = (0..(e - s))
            .map(|p| if is_lit(lm, p) { args[s + p] } else { resolve(alias, args[s + p]) })
            .collect();
        if (fl & 2) != 0 && cargs.len() == 2 && cargs[0] > cargs[1] {
            cargs.swap(0, 1);
        }
        groups.entry(ExprKey { op: op[i], ty: ty[i], dec: dec[i], args: cargs })
            .or_default()
            .push((bi, pos[i], i));
    }
    let mut order: Vec<_> = groups.into_values().filter(|v| v.len() >= 2).collect();
    order.sort_by_key(|v| (v[0].0, v[0].1));
    let mut out_lca = Vec::new();
    let mut out_chosen = Vec::new();
    for list in order {
        let acc = list[1..].iter().fold(list[0].0 as u32, |a, &(b, _, _)| lca_rs(idom, ss, se, a, b as u32));
        if (acc as usize) >= nb || idom[acc as usize] == NONE { continue; }
        if list.iter().any(|&(b, _, _)| nest_id[b] != nest_id[acc as usize]) { continue; }
        let chosen = list.iter().position(|&(b, _, _)| b as u32 == acc)
            .unwrap_or_else(|| list.iter().enumerate().min_by_key(|(_, (_, p, _))| *p).unwrap().0);
        out_lca.push(acc);
        out_chosen.push(chosen as u32);
    }
    (out_lca.len(), out_lca, out_chosen)
}

#[allow(clippy::too_many_arguments)]
pub fn matched_lca_groups(
    ni: usize, nb: usize,
    op: &[u32], ty: &[u32], dec: &[u8], flags: &[u8], blk: &[u32], pos: &[u32],
    aoff: &[u32], args: &[u32], alias: &[u32], idom: &[u32], ss: &[u32], se: &[u32],
    nest_id: &[u32], sc: &mut MeshLcaScratch,
    ht_head: &mut [u32], grp_next: &mut [u32], grp_rep: &mut [u32],
    grp_cnt: &mut [u32], grp_head: &mut [u32], grp_tail: &mut [u32], inst_next: &mut [u32],
) -> usize {
    sc.ensure(ni, args.len());
    let hm = ht_head.len() - 1;
    let mut ng = 0usize;
    for i in 0..ni {
        let fl = flags[i];
        if (fl & 1) == 0 { continue; }
        let bi = blk[i] as usize;
        if bi >= nb || idom[bi] == NONE { continue; }
        let (s, e) = (aoff[i] as usize, aoff[i + 1] as usize);
        let alen = e - s;
        let lm = (fl >> 2) & 3;
        for p in 0..alen {
            let raw = args[s + p];
            sc.canon_args[s + p] = if is_lit(lm, p) { raw } else { resolve(alias, raw) };
        }
        if (fl & 2) != 0 && alen == 2 && sc.canon_args[s] > sc.canon_args[s + 1] {
            sc.canon_args.swap(s, s + 1);
        }
        let mut h = mix64(op[i] as u64 ^ ((ty[i] as u64) << 20) ^ ((dec[i] as u64) << 48) ^ ((alen as u64) << 52));
        for hp in 0..alen {
            h = mix64(h ^ (sc.canon_args[s + hp] as u64).wrapping_add((hp as u64).wrapping_mul(0x9e37_79b9)));
        }
        let bkt = (h as usize) & hm;
        let mut found = NONE;
        let mut g = ht_head[bkt];
        while g != NONE {
            let gu = g as usize;
            let r = grp_rep[gu] as usize;
            if op[r] == op[i] && ty[r] == ty[i] && dec[r] == dec[i] {
                let (rs, re) = (aoff[r] as usize, aoff[r + 1] as usize);
                if re - rs == alen && sc.canon_args[rs..re] == sc.canon_args[s..e] {
                    found = g;
                    break;
                }
            }
            g = grp_next[gu];
        }
        if found != NONE {
            let gu = found as usize;
            inst_next[grp_tail[gu] as usize] = i as u32;
            inst_next[i] = NONE;
            grp_tail[gu] = i as u32;
            grp_cnt[gu] += 1;
        } else {
            grp_next[ng] = ht_head[bkt];
            ht_head[bkt] = ng as u32;
            grp_rep[ng] = i as u32;
            grp_cnt[ng] = 1;
            grp_head[ng] = i as u32;
            grp_tail[ng] = i as u32;
            inst_next[i] = NONE;
            ng += 1;
        }
    }
    for &rep in grp_rep.iter().take(ng) {
        let r = rep as usize;
        let (s, e) = (aoff[r] as usize, aoff[r + 1] as usize);
        let alen = e - s;
        let mut h = mix64(op[r] as u64 ^ ((ty[r] as u64) << 20) ^ ((dec[r] as u64) << 48) ^ ((alen as u64) << 52));
        for hp in 0..alen {
            h = mix64(h ^ (sc.canon_args[s + hp] as u64).wrapping_add((hp as u64).wrapping_mul(0x9e37_79b9)));
        }
        ht_head[(h as usize) & hm] = NONE;
    }
    let mut nd = 0usize;
    let mut cur = 0usize;
    for gi in 0..ng {
        let cnt = grp_cnt[gi] as usize;
        if cnt < 2 { continue; }
        let mut ci = grp_head[gi];
        let mut acc = blk[ci as usize];
        for step in 0..cnt {
            if step > 0 { acc = lca_rs(idom, ss, se, acc, blk[ci as usize]); }
            ci = inst_next[ci as usize];
        }
        if (acc as usize) >= nb || idom[acc as usize] == NONE { continue; }
        let acc_nest = nest_id[acc as usize];
        let (mut ok, mut chosen_in_cur, mut min_pos, mut min_k) = (true, NONE, NONE, 0u32);
        let mut ci2 = grp_head[gi];
        for step in 0..cnt {
            let b = blk[ci2 as usize];
            if nest_id[b as usize] != acc_nest { ok = false; break; }
            if chosen_in_cur == NONE && b == acc { chosen_in_cur = step as u32; }
            let p2 = pos[ci2 as usize];
            if min_pos == NONE || p2 < min_pos { min_pos = p2; min_k = step as u32; }
            ci2 = inst_next[ci2 as usize];
        }
        if !ok { continue; }
        sc.out_off[nd] = cur as u32;
        let mut ci3 = grp_head[gi];
        for _ in 0..cnt {
            sc.out_inst[cur] = ci3;
            cur += 1;
            ci3 = inst_next[ci3 as usize];
        }
        sc.out_lca[nd] = acc;
        sc.out_chosen[nd] = if chosen_in_cur != NONE { chosen_in_cur } else { min_k };
        nd += 1;
    }
    sc.out_off[nd] = cur as u32;
    nd
}

// ── 2. licm_loop_scan: Live HashSet vs Matched Flat Rust ────────────────────

#[allow(clippy::too_many_arguments)]
pub fn live_licm_loop_scan(
    nb: usize,
    pred_off: &[u32], pred_dst: &[u32], succ_off: &[u32], succ_dst: &[u32],
    idom: &[u32], reach: &[u8], ss: &[u32], se: &[u32],
    loop_after: &[u32], pre_br_tgt: &[u32], blk_tk: &[u8], blk_tm: &[u32],
) -> usize {
    let mut n_loops = 0usize;
    for h in 0..nb {
        if reach[h] == 0 || loop_after[h] == NONE { continue; }
        let after = (loop_after[h] < nb as u32).then_some(loop_after[h]);
        let pre = idom[h];
        if pre == NONE || pre as usize == h || reach[pre as usize] == 0 || pre_br_tgt[pre as usize] as usize != h { continue; }
        let loop_blks: HashSet<u32> = (0..nb as u32)
            .filter(|&b| reach[b as usize] != 0 && contains(ss, se, h as u32, b) && !after.is_some_and(|a| contains(ss, se, a, b)))
            .collect();
        if loop_blks.contains(&pre) { continue; }
        if pred_dst[pred_off[h] as usize..pred_off[h + 1] as usize].iter().any(|&p| p != pre && !loop_blks.contains(&p)) { continue; }
        let mut seen = HashSet::from([h as u32]);
        let mut cur = h as u32;
        loop {
            let nxt = match blk_tk[cur as usize] {
                1 => Some(blk_tm[cur as usize]),
                2 => {
                    let m = blk_tm[cur as usize];
                    if contains(ss, se, cur, m) {
                        let mut vis = HashSet::new();
                        let mut q = VecDeque::new();
                        for &s in &succ_dst[succ_off[cur as usize] as usize..succ_off[cur as usize + 1] as usize] {
                            if s != m && vis.insert(s) { q.push_back(s); }
                        }
                        let mut ok = true;
                        while let Some(u) = q.pop_front() {
                            if !loop_blks.contains(&u) { ok = false; break; }
                            for &v in &succ_dst[succ_off[u as usize] as usize..succ_off[u as usize + 1] as usize] {
                                if v != m && vis.insert(v) { q.push_back(v); }
                            }
                        }
                        ok.then_some(m)
                    } else { None }
                }
                _ => None,
            };
            let Some(n) = nxt.filter(|n| loop_blks.contains(n) && seen.insert(*n)) else { break };
            cur = n;
        }
        n_loops += 1;
    }
    n_loops
}

// ── 3. sink_build_uses: Live HashMap vs Matched Flat Rust ────────────────────

pub fn live_sink_build_uses(
    ni: usize, alive: &[u8], blk: &[u32], uoff: &[u32], uraw: &[u32],
) -> HashMap<u32, Vec<u32>> {
    let mut uses: HashMap<u32, Vec<u32>> = HashMap::new();
    for i in 0..ni {
        if alive[i] != 0 {
            let b = blk[i];
            for &id in &uraw[uoff[i] as usize..uoff[i + 1] as usize] {
                uses.entry(id).or_default().push(b);
            }
        }
    }
    uses
}

#[allow(clippy::too_many_arguments)]
pub fn matched_sink_build_uses(
    ni: usize, id_len: usize, alive: &[u8], blk: &[u32], uoff: &[u32], uraw: &[u32],
    use_off: &mut [u32], cursor: &mut [u32], use_bi: &mut [u32], inst_use_slot: &mut [u32],
) -> usize {
    use_off[..=id_len].fill(0);
    for i in 0..ni {
        if alive[i] != 0 {
            for &id in &uraw[uoff[i] as usize..uoff[i + 1] as usize] {
                if (id as usize) < id_len { use_off[id as usize + 1] += 1; }
            }
        }
    }
    cursor[..id_len].copy_from_slice(&use_off[..id_len]);
    for p in 0..id_len {
        use_off[p + 1] += use_off[p];
    }
    for i in 0..ni {
        if alive[i] != 0 {
            let b = blk[i];
            for p in uoff[i] as usize..uoff[i + 1] as usize {
                let id = uraw[p] as usize;
                if id < id_len {
                    let dst = cursor[id] as usize;
                    use_bi[dst] = b;
                    inst_use_slot[p] = dst as u32;
                    cursor[id] += 1;
                } else {
                    inst_use_slot[p] = NONE;
                }
            }
        }
    }
    use_off[id_len] as usize
}

pub fn matched_rewrite_ids(count: usize, alias: &[u32], ids: &mut [u32]) -> usize {
    let mut changed = 0usize;
    for slot in &mut ids[..count] {
        let orig = *slot;
        if let Some(&nxt) = alias.get(orig as usize) && nxt != orig && nxt != NONE {
            *slot = resolve(alias, nxt);
            changed += 1;
        }
    }
    changed
}
