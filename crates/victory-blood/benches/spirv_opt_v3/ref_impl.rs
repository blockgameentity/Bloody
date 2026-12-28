fn live_rust(w: &Workload) -> Vec<u32> {
    let mut phi_out = vec![vec![0u64; w.set_words]; w.nb];
    for &(b, wi, bits) in &w.phi_triples {
        phi_out[b as usize][wi as usize] |= bits;
    }
    let live_out = |b: usize, live_in: &[Vec<u64>]| {
        let mut live = phi_out[b].clone();
        for &s in &w.succ_dst[w.succ_off[b] as usize..w.succ_off[b + 1] as usize] {
            live.iter_mut().zip(&live_in[s as usize]).for_each(|(a, b)| *a |= b);
        }
        live
    };
    let mut live_in = vec![vec![0u64; w.set_words]; w.nb];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..w.nb).rev() {
            let mut live = live_out(b, &live_in);
            for k in (w.blk_first[b] as usize..w.blk_end[b] as usize).rev() {
                let d = w.def_val[k];
                if d != NONE { live[d as usize / 64] &= !(1 << (d as usize % 64)); }
                for &u in &w.use_val[w.use_off[k] as usize..w.use_off[k + 1] as usize] {
                    live[u as usize / 64] |= 1 << (u as usize % 64);
                }
            }
            if live != live_in[b] { live_in[b] = live; changed = true; }
        }
    }
    (0..w.nb)
        .map(|b| {
            let mut live = live_out(b, &live_in);
            let mut now: u32 = (0..w.nv)
                .filter(|&v| live[v / 64] >> (v % 64) & 1 != 0)
                .map(|v| w.cost[v])
                .sum();
            let mut peak = now;
            for k in (w.blk_first[b] as usize..w.blk_end[b] as usize).rev() {
                if w.is_phi[k] != 0 { continue; }
                let d = w.def_val[k];
                if d != NONE && live[d as usize / 64] >> (d as usize % 64) & 1 != 0 {
                    live[d as usize / 64] &= !(1 << (d as usize % 64));
                    now -= w.cost[d as usize];
                }
                for &u in &w.use_val[w.use_off[k] as usize..w.use_off[k + 1] as usize] {
                    if live[u as usize / 64] >> (u as usize % 64) & 1 == 0 {
                        live[u as usize / 64] |= 1 << (u as usize % 64);
                        now += w.cost[u as usize];
                    }
                }
                peak = peak.max(now);
            }
            peak
        })
        .collect()
}

fn matched_rust(w: &Workload, sc: &mut LicmPeaksScratch, peak_out: &mut [u32]) {
    const BIG_Q: usize = 128;
    const BIG_OUT: usize = 256;
    let nb = w.nb;
    let nv = w.nv;
    let nb4 = nb * 4;
    let max_pairs = w.evt_blk.len();
    sc.ensure(nb, nv, max_pairs);
    let kill_tag = &mut sc.kill_tag[..nb];
    let in_tag = &mut sc.in_tag[..nb];
    let out_tag = &mut sc.out_tag[..nb];
    let queue = &mut sc.queue[..BIG_Q];
    let out_q = &mut sc.out_q[..BIG_OUT];
    let big_vars = &mut sc.big_vars[..nv];
    let batch_gen = &mut sc.batch_gen[..nb4];
    let batch_kill = &mut sc.batch_kill[..nb4];
    let batch_phi = &mut sc.batch_phi[..nb4];
    let batch_live = &mut sc.batch_live[..nb4];
    let live_out_cost = &mut sc.live_out_cost[..nb];
    let pair_blk = &mut sc.pair_blk[..max_pairs];
    let pair_val = &mut sc.pair_val[..max_pairs];
    kill_tag.fill(0);
    in_tag.fill(0);
    out_tag.fill(0);
    live_out_cost.fill(0);
    let mut epoch = 0u32;
    let mut pair_n = 0usize;
    let mut big_n = 0usize;
    for v in 0..nv {
        let c = w.cost[v];
        let es = w.var_blk_off[v] as usize;
        let ee = w.var_blk_off[v + 1] as usize;
        if c == 0 || es >= ee { continue; }
        let mut any_seed = false;
        let mut any_phi = false;
        for &fl in &w.evt_flags[es..ee] {
            if (fl & 6) != 0 { any_seed = true; if (fl & 4) != 0 { any_phi = true; } }
        }
        if !any_seed { continue; }
        epoch = epoch.wrapping_add(1);
        if epoch == 0 { kill_tag.fill(0); in_tag.fill(0); out_tag.fill(0); epoch = 1; }
        let (mut qh, mut qt, mut on, mut is_big) = (0usize, 0usize, 0usize, false);
        for ei in es..ee {
            let b = w.evt_blk[ei] as usize;
            let fl = w.evt_flags[ei];
            if (fl & 1) != 0 { kill_tag[b] = epoch; }
            if (fl & 4) != 0 && out_tag[b] != epoch {
                out_tag[b] = epoch;
                if on >= BIG_OUT { is_big = true; break; }
                out_q[on] = b as u32;
                on += 1;
            }
            if (fl & 2) != 0 && in_tag[b] != epoch {
                in_tag[b] = epoch;
                if qt >= BIG_Q { is_big = true; break; }
                queue[qt] = b as u32;
                qt += 1;
            }
        }
        if !is_big && any_phi {
            for ei in es..ee {
                if (w.evt_flags[ei] & 4) != 0 {
                    let b = w.evt_blk[ei] as usize;
                    if kill_tag[b] != epoch && in_tag[b] != epoch {
                        in_tag[b] = epoch;
                        if qt >= BIG_Q { is_big = true; break; }
                        queue[qt] = b as u32;
                        qt += 1;
                    }
                }
            }
        }
        while !is_big && qh < qt {
            let cur = queue[qh] as usize;
            qh += 1;
            for &p in &w.pred_dst[w.pred_off[cur] as usize..w.pred_off[cur + 1] as usize] {
                let pi = p as usize;
                if out_tag[pi] != epoch {
                    out_tag[pi] = epoch;
                    if on >= BIG_OUT { is_big = true; break; }
                    out_q[on] = p;
                    on += 1;
                    if kill_tag[pi] != epoch && in_tag[pi] != epoch {
                        in_tag[pi] = epoch;
                        if qt >= BIG_Q { is_big = true; break; }
                        queue[qt] = p;
                        qt += 1;
                    }
                }
            }
        }
        if is_big {
            big_vars[big_n] = v as u32;
            big_n += 1;
        } else {
            for &ob in &out_q[..on] {
                live_out_cost[ob as usize] = live_out_cost[ob as usize].wrapping_add(c);
            }
            for ei in es..ee {
                if (w.evt_flags[ei] & 3) != 0 && out_tag[w.evt_blk[ei] as usize] == epoch {
                    pair_blk[pair_n] = w.evt_blk[ei];
                    pair_val[pair_n] = v as u32;
                    pair_n += 1;
                }
            }
        }
    }

    let mut bs = 0usize;
    while bs < big_n {
        let blen = (big_n - bs).min(256);
        batch_gen.fill(0);
        batch_kill.fill(0);
        batch_phi.fill(0);
        batch_live.fill(0);
        let (mut m1, mut m2, mut m4, mut mo) = ([0u64; 4], [0u64; 4], [0u64; 4], [0u64; 4]);
        for li in 0..blen {
            let bv = big_vars[bs + li] as usize;
            let lane = li >> 6;
            let bit = 1u64 << (li & 63);
            match w.cost[bv] {
                1 => m1[lane] |= bit,
                2 => m2[lane] |= bit,
                4 => m4[lane] |= bit,
                _ => mo[lane] |= bit,
            }
            for ei in w.var_blk_off[bv] as usize..w.var_blk_off[bv + 1] as usize {
                let idx = w.evt_blk[ei] as usize * 4 + lane;
                let fl = w.evt_flags[ei];
                if (fl & 1) != 0 { batch_kill[idx] |= bit; }
                if (fl & 2) != 0 { batch_gen[idx] |= bit; }
                if (fl & 4) != 0 { batch_phi[idx] |= bit; }
            }
        }
        let mut chg = true;
        while chg {
            chg = false;
            for b in (0..nb).rev() {
                let base = b * 4;
                let mut o = [batch_phi[base], batch_phi[base + 1], batch_phi[base + 2], batch_phi[base + 3]];
                for &s in &w.succ_dst[w.succ_off[b] as usize..w.succ_off[b + 1] as usize] {
                    let sb = s as usize * 4;
                    for k in 0..4 { o[k] |= batch_live[sb + k]; }
                }
                let mut diff = 0u64;
                let mut n = [0u64; 4];
                for k in 0..4 {
                    n[k] = batch_gen[base + k] | (o[k] & !batch_kill[base + k]);
                    diff |= n[k] ^ batch_live[base + k];
                }
                if diff != 0 {
                    batch_live[base..base + 4].copy_from_slice(&n);
                    chg = true;
                }
            }
        }
        for b in 0..nb {
            let base = b * 4;
            let mut o = [batch_phi[base], batch_phi[base + 1], batch_phi[base + 2], batch_phi[base + 3]];
            for &s in &w.succ_dst[w.succ_off[b] as usize..w.succ_off[b + 1] as usize] {
                let sb = s as usize * 4;
                for k in 0..4 { o[k] |= batch_live[sb + k]; }
            }
            if (o[0] | o[1] | o[2] | o[3]) != 0 {
                let mut add = 0u32;
                for k in 0..4 {
                    let ow = o[k];
                    add = add.wrapping_add(
                        (ow & m1[k]).count_ones()
                            + ((ow & m2[k]).count_ones() << 1)
                            + ((ow & m4[k]).count_ones() << 2),
                    );
                    let mut rem = ow & mo[k];
                    while rem != 0 {
                        let bit = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        add = add.wrapping_add(w.cost[big_vars[bs + k * 64 + bit] as usize]);
                    }
                }
                live_out_cost[b] = live_out_cost[b].wrapping_add(add);
            }
        }
        for li in 0..blen {
            let bv = big_vars[bs + li] as usize;
            let lane = li >> 6;
            let bit = 1u64 << (li & 63);
            for ei in w.var_blk_off[bv] as usize..w.var_blk_off[bv + 1] as usize {
                if (w.evt_flags[ei] & 3) != 0 {
                    let eb = w.evt_blk[ei] as usize;
                    let mut ow = batch_phi[eb * 4 + lane];
                    for &s in &w.succ_dst[w.succ_off[eb] as usize..w.succ_off[eb + 1] as usize] {
                        ow |= batch_live[s as usize * 4 + lane];
                    }
                    if (ow & bit) != 0 {
                        pair_blk[pair_n] = eb as u32;
                        pair_val[pair_n] = bv as u32;
                        pair_n += 1;
                    }
                }
            }
        }
        bs += blen;
    }

    let pair_off = &mut sc.pair_off[..nb + 1];
    let pair_val_csr = &mut sc.pair_val_csr[..pair_n];
    pair_off.fill(0);
    for &b in &pair_blk[..pair_n] { pair_off[b as usize + 1] += 1; }
    for b in 0..nb { let s = pair_off[b]; kill_tag[b] = s; pair_off[b + 1] += s; }
    for i in 0..pair_n {
        let b = pair_blk[i] as usize;
        let pos = kill_tag[b] as usize;
        kill_tag[b] += 1;
        pair_val_csr[pos] = pair_val[i];
    }

    let in_set = &mut sc.in_set[..nv];
    in_set.fill(0);
    let mut epoch = 0u32;
    for b in 0..nb {
        epoch = epoch.wrapping_add(1);
        if epoch == 0 { in_set.fill(0); epoch = 1; }
        for &pv in &pair_val_csr[pair_off[b] as usize..pair_off[b + 1] as usize] {
            in_set[pv as usize] = epoch;
        }
        let mut now = live_out_cost[b];
        let mut best = now;
        let first = w.blk_first[b] as usize;
        let mut k = w.blk_end[b] as usize;
        while k > first {
            k -= 1;
            if w.is_phi[k] == 0 {
                let d = w.def_val[k];
                if d != NONE && in_set[d as usize] == epoch {
                    in_set[d as usize] = 0;
                    now = now.wrapping_sub(w.cost[d as usize]);
                }
                for &u in &w.use_val[w.use_off[k] as usize..w.use_off[k + 1] as usize] {
                    let ui = u as usize;
                    if in_set[ui] != epoch {
                        in_set[ui] = epoch;
                        now = now.wrapping_add(w.cost[ui]);
                    }
                }
                if now > best { best = now; }
            }
        }
        peak_out[b] = best;
    }
}

