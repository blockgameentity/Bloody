//! Live `frame_graph::elide` and `same_layout_images_tight` reference copies
//! plus matched flat-SoA safe Rust implementations for fair head-to-head timing.

use super::ref_impl::{
    AC_MEMORY_READ, AC_MEMORY_WRITE, ALL_WRITES, EVERYTHING, MemB, PS_ALL_COMMANDS,
    PS_ALL_GRAPHICS, PS_COMPUTE_SHADER, PS_DRAW_INDIRECT, PS_VERTEX_SHADER,
    AC_INDIRECT_CMD_READ, ALL_READS,
    expand_access, expand_stages, logically_earlier, logically_later,
};
use victory_blood::barrier_plan::{
    EV_DEP_NONTITLE, EV_DEP_TITLE, EV_EDGE, EV_FORGET_NON, EV_FORGET_TITLE, EV_GLOBAL,
    EV_LEFT_OUT, EV_MUST_KEEP, EV_SAME_IMG, EV_WORK, EnhancedResult, ReduceScratch, UNMODELLED,
};

#[inline(always)]
fn sync_to_stage_fast(sync: u32) -> u64 {
    if sync == 0 { return 0; }
    const KNOWN: u32 = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x8000;
    if sync & 0x1 != 0 || sync & !KNOWN != 0 { return PS_ALL_COMMANDS; }
    let mut out = 0u64;
    if sync & 0x2 != 0 { out |= super::ref_impl::PS_ALL_GRAPHICS; }
    if sync & 0x4 != 0 { out |= super::ref_impl::PS_INDEX_INPUT; }
    if sync & 0x3008 != 0 { out |= super::ref_impl::PS_VERTEX_ATTR_INPUT | super::ref_impl::PS_PRE_RAST; }
    if sync & 0x1010 != 0 { out |= super::ref_impl::PS_FRAGMENT_SHADER; }
    if sync & 0x20 != 0 { out |= super::ref_impl::PS_EARLY_FRAG_TESTS | super::ref_impl::PS_LATE_FRAG_TESTS; }
    if sync & 0x40 != 0 { out |= super::ref_impl::PS_COLOR_OUT; }
    if sync & 0xb680 != 0 { out |= PS_COMPUTE_SHADER; }
    if sync & 0x8600 != 0 { out |= super::ref_impl::PS_ALL_TRANSFER; }
    if sync & 0x800 != 0 { out |= PS_DRAW_INDIRECT; }
    out
}

#[inline(always)]
fn access_to_vk_fast(access: u32, is_src: bool) -> u64 {
    let generic = if is_src { AC_MEMORY_WRITE } else { AC_MEMORY_READ | AC_MEMORY_WRITE };
    if access == 0x8000_0000 { return 0; }
    if access == 0 { return generic; }
    let mut out = 0u64;
    if access & 0x1 != 0 { out |= super::ref_impl::AC_VERTEX_ATTR_READ; }
    if access & 0x2 != 0 { out |= super::ref_impl::AC_UNIFORM_READ; }
    if access & 0x4 != 0 { out |= super::ref_impl::AC_INDEX_READ; }
    if access & 0x8 != 0 { out |= super::ref_impl::AC_COLOR_READ | super::ref_impl::AC_COLOR_WRITE; }
    if access & 0x10 != 0 { out |= super::ref_impl::AC_SHADER_READ | super::ref_impl::AC_SHADER_WRITE; }
    if access & 0x20 != 0 { out |= super::ref_impl::AC_DS_WRITE | super::ref_impl::AC_DS_READ; }
    if access & 0x40 != 0 { out |= super::ref_impl::AC_DS_READ; }
    if access & 0x80 != 0 { out |= super::ref_impl::AC_SHADER_READ; }
    if access & 0x100 != 0 { out |= generic; }
    if access & 0x200 != 0 { out |= AC_INDIRECT_CMD_READ; }
    if access & 0x1400 != 0 { out |= super::ref_impl::AC_TRANSFER_WRITE; }
    if access & 0x2800 != 0 { out |= super::ref_impl::AC_TRANSFER_READ; }
    if access & 0x14000 != 0 { out |= AC_MEMORY_READ; }
    if access & 0x8000 != 0 { out |= AC_MEMORY_WRITE; }
    if out == 0 { return generic; }
    if is_src { out & ALL_WRITES } else { out }
}

pub fn enhanced_matched(barriers: &[[u32; 4]], drop_cross_r2r: bool, sync_none: bool, exact_indirect: bool) -> EnhancedResult {
    let (mut ss, mut ds, mut sa, mut da) = (0u64, 0u64, 0u64, 0u64);
    let mut dropped_any_r2r = false;
    let (mut half_reads, mut half_src, mut half_dst, mut half_acc) = (0u64, 0u64, 0u64, 0u64);
    let (mut any_whole, mut any_half) = (false, false);
    let mut stats = [0u64; 9];
    for &[sb, sa_raw, ab, aa] in barriers {
        let s_b = sync_to_stage_fast(sb);
        let s_a = sync_to_stage_fast(sa_raw);
        let va_b = access_to_vk_fast(ab, true);
        let va_a = access_to_vk_fast(aa, false);
        let rb = ab == 0x8000_0000 || (ab != 0 && ab & (0x8 | 0x10 | 0x20 | 0x100 | 0x400 | 0x1000 | 0x10000) == 0);
        let ra = aa == 0x8000_0000 || (aa != 0 && aa & (0x8 | 0x10 | 0x20 | 0x100 | 0x400 | 0x1000 | 0x10000) == 0);
        let is_ask_r2r = rb && ra;
        let concrete_r2r = sb != 0 && sa_raw != 0 && s_b != PS_ALL_COMMANDS && s_a != PS_ALL_COMMANDS
            && ab != 0 && aa != 0 && ab != 0x8000_0000 && aa != 0x8000_0000
            && (ab | aa) & 0x40 == 0 && va_b == 0 && (va_a & ALL_WRITES) == 0;
        let droppable = concrete_r2r && (drop_cross_r2r
            || (matches!((expand_stages(s_b), expand_stages(s_a)), (Some(eb), Some(ea)) if eb & ea == ea) && (ab & aa == aa)));
        if droppable {
            dropped_any_r2r = true;
            stats[0] += 1;
            continue;
        }
        if sync_none {
            let half = (sb == 0) != (sa_raw == 0);
            if half && is_ask_r2r && (ab | aa) & 0x40 == 0 && aa & 0x200 == 0
                && s_b != PS_ALL_COMMANDS && s_a != PS_ALL_COMMANDS
                && va_b == 0 && (va_a & ALL_WRITES) == 0
            {
                half_reads += 1;
                half_src |= s_b;
                half_dst |= s_a;
                if s_a != 0 { half_acc |= va_a; }
                continue;
            }
            any_half |= half;
            any_whole |= sb != 0 && sa_raw != 0;
        }
        if is_ask_r2r {
            if sb == 0 || sa_raw == 0 { stats[4] += 1; }
            else if s_b == PS_ALL_COMMANDS || s_a == PS_ALL_COMMANDS { stats[5] += 1; }
            else if ab == 0x8000_0000 || aa == 0x8000_0000 { stats[6] += 1; }
            else if (ab | aa) & 0x40 != 0 { stats[7] += 1; }
            else if concrete_r2r { stats[8] += 1; }
        }
        ss |= s_b;
        ds |= s_a;
        if s_b != 0 { sa |= va_b; }
        if s_a != 0 { da |= va_a; }
    }
    if half_reads != 0 {
        if any_whole && !any_half {
            stats[2] += half_reads;
            stats[3] = u64::from((ss & half_src) != half_src || (ds & half_dst) != half_dst);
        } else {
            ss |= half_src;
            ds |= half_dst;
            da |= half_acc;
            stats[4] += half_reads;
        }
    }
    let (mut kind, mut widened, mut omitted) = (0u64, false, false);
    if ss == 0 || ds == 0 {
        if dropped_any_r2r && ss == 0 && ds == 0 { stats[1] = 1; }
    } else if ss == PS_ALL_COMMANDS && ds == PS_ALL_COMMANDS {
        kind = 1;
        sa = ALL_WRITES;
        da = ALL_READS | ALL_WRITES;
    } else {
        kind = 2;
        let guards = sa != 0 && ((ds & (PS_COMPUTE_SHADER | PS_ALL_GRAPHICS | PS_VERTEX_SHADER)) != 0 || (ss & PS_COMPUTE_SHADER) != 0);
        if (da & AC_INDIRECT_CMD_READ) != 0 || guards {
            let already = (da & AC_INDIRECT_CMD_READ) != 0 || ((ds & PS_DRAW_INDIRECT) != 0 && (da & AC_MEMORY_READ) != 0);
            let without = guards && !already;
            if without && exact_indirect { omitted = true; }
            else {
                ds |= PS_DRAW_INDIRECT;
                da |= AC_INDIRECT_CMD_READ;
                widened = without;
            }
        }
    }
    EnhancedResult {
        kind, widened_without_bit: widened, indirect_omitted: omitted,
        src_stage: ss, dst_stage: ds, src_access: sa, dst_access: da, stats,
    }
}

#[allow(clippy::too_many_arguments)] // bench mirrors live SoA reducer signature
pub fn reduce_memory_matched_soa(
    src_s: &mut [u64],
    dst_s: &mut [u64],
    src_a: &mut [u64],
    dst_a: &mut [u64],
    count: usize,
    tight: bool,
    tight_v2: bool,
    scratch: &mut ReduceScratch,
) -> (usize, usize, usize) {
    scratch.ensure(count);
    let o_ds = count;
    let o_sa = count * 2;
    let o_da = count * 3;
    let o_al = count * 4;
    let mut n = 0usize;
    for r in 0..count {
        let (ss, ds, sa, da) = (src_s[r], dst_s[r], src_a[r], dst_a[r]);
        if !((ss == 0 && ds == 0) || (ss == 0 && sa == 0 && da == 0) || (ds == 0 && sa == 0 && da == 0)) {
            src_s[n] = ss; dst_s[n] = ds; src_a[n] = sa; dst_a[n] = da;
            n += 1;
        }
    }
    if n < 2 { return (n, 0, 0); }
    let mut cn = 0usize;
    for ci in 0..n {
        let (ss, ds, sa, da) = (src_s[ci], dst_s[ci], src_a[ci], dst_a[ci]);
        let mut found = false;
        for cj in 0..cn {
            if src_s[cj] == ss && dst_s[cj] == ds {
                src_a[cj] |= sa;
                dst_a[cj] |= da;
                found = true;
                break;
            }
        }
        if !found {
            src_s[cn] = ss; dst_s[cn] = ds; src_a[cn] = sa; dst_a[cn] = da;
            cn += 1;
        }
    }
    n = cn;
    if n < 2 { return (n, 0, 0); }
    let mut subsumed = 0usize;
    if n <= if tight || tight_v2 { 256 } else { 64 } {
        let mut any_unmod = false;
        for i in 0..n {
            let es = expand_stages(src_s[i]).unwrap_or(UNMODELLED);
            let ed = expand_stages(dst_s[i]).unwrap_or(UNMODELLED);
            let ea = expand_access(src_a[i]).unwrap_or(UNMODELLED);
            let eb = expand_access(dst_a[i]).unwrap_or(UNMODELLED);
            scratch.buf[i] = es; scratch.buf[o_ds + i] = ed;
            scratch.buf[o_sa + i] = ea; scratch.buf[o_da + i] = eb;
            any_unmod |= es == UNMODELLED || ed == UNMODELLED || ea == UNMODELLED || eb == UNMODELLED;
            scratch.buf[o_al + i] = 1;
        }
        for k in 0..n {
            let (ess, eds, esa, eda) = (scratch.buf[k], scratch.buf[o_ds + k], scratch.buf[o_sa + k], scratch.buf[o_da + k]);
            let mut cov = false;
            if !any_unmod {
                for j in 0..n {
                    if j != k && scratch.buf[o_al + j] != 0
                        && (scratch.buf[j] & ess) == ess
                        && (scratch.buf[o_ds + j] & eds) == eds
                        && (scratch.buf[o_sa + j] & esa) == esa
                        && (scratch.buf[o_da + j] & eda) == eda
                    { cov = true; break; }
                }
            } else {
                for j in 0..n {
                    if j != k && scratch.buf[o_al + j] != 0 {
                        let ok = ((src_s[j] & src_s[k]) == src_s[k] || (ess != UNMODELLED && scratch.buf[j] != UNMODELLED && (scratch.buf[j] & ess) == ess))
                            && ((dst_s[j] & dst_s[k]) == dst_s[k] || (eds != UNMODELLED && scratch.buf[o_ds + j] != UNMODELLED && (scratch.buf[o_ds + j] & eds) == eds))
                            && ((src_a[j] & src_a[k]) == src_a[k] || (esa != UNMODELLED && scratch.buf[o_sa + j] != UNMODELLED && (scratch.buf[o_sa + j] & esa) == esa))
                            && ((dst_a[j] & dst_a[k]) == dst_a[k] || (eda != UNMODELLED && scratch.buf[o_da + j] != UNMODELLED && (scratch.buf[o_da + j] & eda) == eda));
                        if ok { cov = true; break; }
                    }
                }
            }
            if cov { scratch.buf[o_al + k] = 0; subsumed += 1; }
        }
        if subsumed != 0 {
            let mut wn = 0;
            for ri in 0..n {
                if scratch.buf[o_al + ri] != 0 {
                    src_s[wn] = src_s[ri]; dst_s[wn] = dst_s[ri];
                    src_a[wn] = src_a[ri]; dst_a[wn] = dst_a[ri];
                    wn += 1;
                }
            }
            n = wn;
        }
    }
    let mut merged = 0usize;
    if tight_v2 && n >= 2 {
        for i in 0..n { scratch.buf[o_al + i] = 1; }
        for i in 0..n {
            if scratch.buf[o_al + i] == 0 { continue; }
            let (mut iss, mut ids, mut isa, mut ida) = (src_s[i], dst_s[i], src_a[i], dst_a[i]);
            for j in (i + 1)..n {
                if scratch.buf[o_al + j] == 0 { continue; }
                let (jss, jds, jsa, jda) = (src_s[j], dst_s[j], src_a[j], dst_a[j]);
                if iss == jss
                    && let Some(ca) = super::ref_impl::covering_access_pub(isa, jsa)
                    && super::ref_impl::can_merge_other_v2_pub(ids, ida, jds, jda)
                {
                    isa = ca; ids |= jds; ida |= jda;
                    scratch.buf[o_al + j] = 0; merged += 1; continue;
                }
                if ids == jds
                    && let Some(ca) = super::ref_impl::covering_access_pub(ida, jda)
                    && super::ref_impl::can_merge_other_v2_pub(iss, isa, jss, jsa)
                {
                    ida = ca; iss |= jss; isa |= jsa;
                    scratch.buf[o_al + j] = 0; merged += 1;
                }
            }
            src_s[i] = iss; dst_s[i] = ids; src_a[i] = isa; dst_a[i] = ida;
        }
        if merged != 0 {
            let mut wn = 0;
            for ri in 0..n {
                if scratch.buf[o_al + ri] != 0 {
                    src_s[wn] = src_s[ri]; dst_s[wn] = dst_s[ri];
                    src_a[wn] = src_a[ri]; dst_a[wn] = dst_a[ri];
                    wn += 1;
                }
            }
            n = wn;
        }
    }
    (n, subsumed, merged)
}

pub fn same_layout_images_live(
    mem: &[MemB],
    imgs: &[(u64, u64, u64, u64, bool)],
    drop_r2r: bool,
    tight: bool,
) -> (Vec<u8>, usize, usize) {
    let stage_cov = |sup, sub| (sup & sub) == sub || matches!((expand_stages(sup), expand_stages(sub)), (Some(a), Some(b)) if (a & b) == b);
    let access_cov = |sup, sub| (sup & sub) == sub || matches!((expand_access(sup), expand_access(sub)), (Some(a), Some(b)) if (a & b) == b);
    let mut keep = Vec::with_capacity(imgs.len());
    let mut dropped = 0usize;
    let mut r2r_dropped = 0usize;
    for &(ss, ds, sa, da, plain) in imgs {
        if !plain { keep.push(1); continue; }
        if ss == 0 && ds == 0 && sa == 0 && da == 0 { keep.push(0); dropped += 1; continue; }
        let both_r2r = sa != 0 && da != 0 && matches!((expand_access(sa), expand_access(da)), (Some(a), Some(b)) if (a & ALL_WRITES) == 0 && (b & ALL_WRITES) == 0);
        if tight && ss != 0 && ds != 0 && both_r2r { keep.push(0); dropped += 1; r2r_dropped += 1; continue; }
        if drop_r2r && both_r2r && stage_cov(ss, ds) { keep.push(0); dropped += 1; continue; }
        let exec_only = sa == 0 && da == 0;
        let cov = mem.iter().any(|m| {
            if exec_only {
                matches!((expand_stages(m.ss), expand_stages(m.ds), expand_stages(ss), expand_stages(ds)),
                    (Some(ms), Some(md), Some(is), Some(id)) if (logically_earlier(ms) & is) == is && (logically_later(md) & id) == id)
            } else {
                stage_cov(m.ss, ss) && stage_cov(m.ds, ds) && access_cov(m.sa, sa) && access_cov(m.da, da)
            }
        });
        keep.push(u8::from(!cov));
        if cov { dropped += 1; }
    }
    (keep, dropped, r2r_dropped)
}

#[derive(Clone, Copy)]
pub struct FlatEv {
    pub kind: u8,
    pub ss: u64,
    pub ds: u64,
    pub sa: u64,
    pub da: u64,
    pub es: u64,
    pub ed: u64,
}

#[inline]
fn covers(p: [u64; 4], s: [u64; 4]) -> bool {
    (p[0] & s[0]) == s[0] && (p[1] & s[1]) == s[1] && (p[2] & s[2]) == s[2] && (p[3] & s[3]) == s[3]
}

pub fn elide_live(ev: &[FlatEv], max_win: usize) -> (Vec<u8>, usize, usize, usize) {
    let mut flags = vec![0u8; ev.len()];
    let mut prev: Vec<(usize, [u64; 4], u64)> = Vec::with_capacity(max_win);
    let mut judged = 0usize;
    for (i, e) in ev.iter().enumerate() {
        let kind = e.kind & 7;
        let must_keep = (e.kind & EV_MUST_KEEP) != 0;
        match kind {
            EV_WORK | EV_EDGE => { for (_, _, su) in &mut prev { *su |= e.es; } }
            EV_DEP_NONTITLE | EV_DEP_TITLE => { for (_, _, su) in &mut prev { *su |= e.ed; } }
            EV_FORGET_NON | EV_FORGET_TITLE => prev.clear(),
            EV_GLOBAL => {
                judged += 1;
                let modelled = e.es != UNMODELLED;
                let sc = [e.ss, e.ds, e.sa, e.da];
                let cover = (modelled && !must_keep).then(|| {
                    prev.iter().rev().find(|(_, p, su)| covers(*p, sc) && (*su & e.es) == 0).map(|&(k, _, _)| k)
                }).flatten();
                if let Some(k) = cover {
                    flags[i] |= EV_LEFT_OUT;
                    flags[k] |= 2;
                } else if modelled {
                    for (_, _, su) in &mut prev { *su |= e.ed; }
                    let mut since = 0u64;
                    let mut p = i;
                    while p > 0 {
                        p -= 1;
                        let pk = ev[p].kind & 7;
                        if pk == EV_WORK || pk == EV_FORGET_NON { break; }
                        if pk == EV_EDGE || pk == EV_DEP_NONTITLE || (flags[p] & EV_LEFT_OUT) != 0 { continue; }
                        if pk == EV_DEP_TITLE || pk == EV_FORGET_TITLE { since |= ev[p].ed; }
                        else if pk == EV_GLOBAL && ev[p].ed == UNMODELLED { since |= EVERYTHING; }
                        else if !covers(sc, [ev[p].ss, ev[p].ds, ev[p].sa, ev[p].da]) { since |= ev[p].ed; }
                    }
                    if prev.len() >= max_win { prev.remove(0); }
                    prev.push((i, sc, since));
                } else { prev.clear(); }
            }
            EV_SAME_IMG => {
                let sc = [e.ss, e.ds, e.sa, e.da];
                let cover = (!must_keep).then(|| {
                    prev.iter().rev().find(|(_, p, su)| covers(*p, sc) && (*su & e.es) == 0).map(|&(k, _, _)| k)
                }).flatten();
                if let Some(k) = cover { flags[i] |= EV_LEFT_OUT; flags[k] |= 2; }
                else { for (_, _, su) in &mut prev { *su |= e.ed; } }
            }
            _ => {}
        }
    }
    let mut next: Vec<([u64; 4], u64)> = Vec::with_capacity(max_win);
    let (mut by_later, mut drops) = (0usize, 0usize);
    for (i, e) in ev.iter().enumerate().rev() {
        let kind = e.kind & 7;
        let must_keep = (e.kind & EV_MUST_KEEP) != 0;
        match kind {
            EV_WORK | EV_EDGE | EV_DEP_NONTITLE | EV_DEP_TITLE => { for (_, su) in &mut next { *su |= e.es; } }
            EV_FORGET_NON | EV_FORGET_TITLE => next.clear(),
            EV_GLOBAL => {
                if flags[i] & EV_LEFT_OUT != 0 { drops += 1; continue; }
                let modelled = e.es != UNMODELLED;
                let sc = [e.ss, e.ds, e.sa, e.da];
                let cov = modelled && !must_keep && (flags[i] & 2) == 0
                    && next.iter().rev().any(|(n, su)| covers(*n, sc) && (*su & e.ed) == 0);
                if cov { flags[i] |= EV_LEFT_OUT; by_later += 1; drops += 1; }
                else if modelled {
                    for (_, su) in &mut next { *su |= e.es; }
                    let mut until = 0u64;
                    for p in (i + 1)..ev.len() {
                        let pk = ev[p].kind & 7;
                        if pk == EV_WORK || pk == EV_FORGET_NON { break; }
                        if pk == EV_EDGE || pk == EV_DEP_NONTITLE || (flags[p] & EV_LEFT_OUT) != 0 { continue; }
                        if pk == EV_DEP_TITLE || pk == EV_FORGET_TITLE { until |= ev[p].es; }
                        else if pk == EV_GLOBAL && ev[p].es == UNMODELLED { until |= EVERYTHING; }
                        else if !covers(sc, [ev[p].ss, ev[p].ds, ev[p].sa, ev[p].da]) { until |= ev[p].es; }
                    }
                    if next.len() >= max_win { next.remove(0); }
                    next.push((sc, until));
                } else { next.clear(); }
            }
            EV_SAME_IMG => {
                if flags[i] & EV_LEFT_OUT != 0 { drops += 1; continue; }
                let sc = [e.ss, e.ds, e.sa, e.da];
                let cov = !must_keep && next.iter().rev().any(|(n, su)| covers(*n, sc) && (*su & e.ed) == 0);
                if cov { flags[i] |= EV_LEFT_OUT; by_later += 1; drops += 1; }
                else { for (_, su) in &mut next { *su |= e.es; } }
            }
            _ => {}
        }
    }
    (flags, judged, by_later, drops)
}
