//! Strict apples-to-apples 3-way pinned-core benchmark:
//! (1) live Rust baseline (from `victory-vulkan` semantics)
//! (2) matched safe Rust (exact same SoA layout & algorithm)
//! (3) Blood AVX2 (`blood/kernels/vk_replay_v2.blood`)
//!
//! Run: `taskset -c 0 cargo bench -p victory-blood --bench vk_replay_v2`

use std::hint::black_box;
use std::time::Instant;

use victory_blood::vk_replay_v2 as vr2;

const PS_DRAW_INDIRECT: u64 = 0x2;
const PS_VERTEX_INPUT: u64 = 0x4;
const PS_VERTEX_SHADER: u64 = 0x8;
const PS_FRAGMENT_SHADER: u64 = 0x80;
const PS_EARLY_FRAG_TESTS: u64 = 0x100;
const PS_LATE_FRAG_TESTS: u64 = 0x200;
const PS_COLOR_OUT: u64 = 0x400;
const PS_COMPUTE_SHADER: u64 = 0x800;
const PS_ALL_TRANSFER: u64 = 0x1000;
const PS_ALL_GRAPHICS: u64 = 0x8000;
const PS_ALL_COMMANDS: u64 = 0x1_0000;
const PS_COPY: u64 = 0x1_0000_0000;
const PS_INDEX_INPUT: u64 = 0x10_0000_0000;
const PS_VERTEX_ATTR_INPUT: u64 = 0x20_0000_0000;
const PS_PRE_RAST: u64 = 0x40_0000_0000;
const PS_TASK_SHADER: u64 = 0x8_0000;
const PS_MESH_SHADER: u64 = 0x10_0000;
const PS_TESS_CONTROL: u64 = 0x10;
const PS_TESS_EVAL: u64 = 0x20;
const PS_GEOMETRY_SHADER: u64 = 0x40;
const PS_COND_RENDERING: u64 = 0x4_0000;
const PS_RAY_TRACING: u64 = 0x20_0000;
const PS_FSR_ATTACHMENT: u64 = 0x40_0000;
const PS_TRANSFORM_FEEDBACK: u64 = 0x100_0000;
const PS_AS_BUILD: u64 = 0x200_0000;
const PS_AS_COPY: u64 = 0x1000_0000;
const PS_RESOLVE: u64 = 0x2_0000_0000;
const PS_BLIT: u64 = 0x4_0000_0000;
const PS_CLEAR: u64 = 0x8_0000_0000;

const AC_INDIRECT_CMD_READ: u64 = 0x1;
const AC_INDEX_READ: u64 = 0x2;
const AC_VERTEX_ATTR_READ: u64 = 0x4;
const AC_UNIFORM_READ: u64 = 0x8;
const AC_INPUT_ATTACH_READ: u64 = 0x10;
const AC_SHADER_READ: u64 = 0x20;
const AC_SHADER_WRITE: u64 = 0x40;
const AC_COLOR_READ: u64 = 0x80;
const AC_COLOR_WRITE: u64 = 0x100;
const AC_DS_READ: u64 = 0x200;
const AC_DS_WRITE: u64 = 0x400;
const AC_TRANSFER_READ: u64 = 0x800;
const AC_TRANSFER_WRITE: u64 = 0x1000;
const AC_MEMORY_READ: u64 = 0x8000;
const AC_MEMORY_WRITE: u64 = 0x1_0000;
const AC_COND_READ: u64 = 0x10_0000;
const AC_AS_READ: u64 = 0x20_0000;
const AC_AS_WRITE: u64 = 0x40_0000;
const AC_SHADER_SAMPLED_READ: u64 = 0x1_0000_0000;
const AC_SHADER_STORAGE_READ: u64 = 0x2_0000_0000;
const AC_SHADER_STORAGE_WRITE: u64 = 0x4_0000_0000;

const ALL_WRITES: u64 = AC_SHADER_WRITE | AC_SHADER_STORAGE_WRITE | AC_COLOR_WRITE | AC_DS_WRITE | AC_TRANSFER_WRITE | AC_MEMORY_WRITE;
const ALL_READS: u64 = AC_SHADER_READ | AC_SHADER_SAMPLED_READ | AC_SHADER_STORAGE_READ | AC_UNIFORM_READ | AC_INDIRECT_CMD_READ | AC_TRANSFER_READ | AC_MEMORY_READ;
const PRE_RAST_EXP: u64 = PS_VERTEX_SHADER | PS_TESS_CONTROL | PS_TESS_EVAL | PS_GEOMETRY_SHADER | PS_TASK_SHADER | PS_MESH_SHADER;
const TRANSFER_ALL: u64 = PS_ALL_TRANSFER | PS_COPY | PS_RESOLVE | PS_BLIT | PS_CLEAR;
const GRAPHICS_ALL: u64 = PS_DRAW_INDIRECT | PS_VERTEX_INPUT | PS_INDEX_INPUT | PS_VERTEX_ATTR_INPUT | PRE_RAST_EXP | PS_PRE_RAST | PS_FRAGMENT_SHADER | PS_EARLY_FRAG_TESTS | PS_LATE_FRAG_TESTS | PS_COLOR_OUT | PS_COND_RENDERING | PS_TRANSFORM_FEEDBACK | PS_FSR_ATTACHMENT | PS_ALL_GRAPHICS;
const EVERYTHING: u64 = GRAPHICS_ALL | TRANSFER_ALL | PS_COMPUTE_SHADER | PS_AS_BUILD | PS_AS_COPY | PS_RAY_TRACING | PS_ALL_COMMANDS;
const SHADER_STAGES: u64 = PS_COMPUTE_SHADER | PS_VERTEX_SHADER | PS_TESS_CONTROL | PS_TESS_EVAL | PS_GEOMETRY_SHADER | PS_PRE_RAST | PS_TASK_SHADER | PS_MESH_SHADER | PS_FRAGMENT_SHADER | PS_ALL_GRAPHICS | PS_RAY_TRACING;
const AC_READS_MODEL: u64 = AC_INDIRECT_CMD_READ | AC_INDEX_READ | AC_VERTEX_ATTR_READ | AC_UNIFORM_READ | AC_INPUT_ATTACH_READ | AC_SHADER_READ | AC_SHADER_SAMPLED_READ | AC_SHADER_STORAGE_READ | AC_COLOR_READ | AC_DS_READ | AC_TRANSFER_READ | AC_COND_READ | AC_AS_READ | AC_MEMORY_READ;
const AC_WRITES_MODEL: u64 = AC_SHADER_WRITE | AC_SHADER_STORAGE_WRITE | AC_COLOR_WRITE | AC_DS_WRITE | AC_TRANSFER_WRITE | AC_AS_WRITE | AC_MEMORY_WRITE;
const AC_MODELLED: u64 = AC_READS_MODEL | AC_WRITES_MODEL;

fn bench_alt<F1, F2, F3>(name: &str, iters: usize, rounds: usize, mut live: F1, mut matched: F2, mut blood: F3)
where
    F1: FnMut() -> u64,
    F2: FnMut() -> u64,
    F3: FnMut() -> u64,
{
    let (v_l, v_m, v_b) = (live(), matched(), blood());
    assert_eq!(v_l, v_b, "{name}: live ({v_l}) != blood ({v_b})");
    assert_eq!(v_m, v_b, "{name}: matched ({v_m}) != blood ({v_b})");
    let (mut t_live, mut t_match, mut t_blood) = (f64::MAX, f64::MAX, f64::MAX);
    let mut acc = 0u64;
    for r in 0..rounds {
        let order = match r % 3 { 0 => [0, 1, 2], 1 => [1, 2, 0], _ => [2, 0, 1] };
        for which in order {
            let t0 = Instant::now();
            match which {
                0 => {
                    for _ in 0..iters { acc ^= black_box(live()); }
                    t_live = t_live.min(t0.elapsed().as_nanos() as f64 / iters as f64);
                }
                1 => {
                    for _ in 0..iters { acc ^= black_box(matched()); }
                    t_match = t_match.min(t0.elapsed().as_nanos() as f64 / iters as f64);
                }
                _ => {
                    for _ in 0..iters { acc ^= black_box(blood()); }
                    t_blood = t_blood.min(t0.elapsed().as_nanos() as f64 / iters as f64);
                }
            }
        }
    }
    black_box(acc);
    let win = if t_blood < t_live && t_blood < t_match { "WIN" } else { "SKIP" };
    println!(
        "{name:<34} live={t_live:7.2} ns | matched={t_match:7.2} ns | blood={t_blood:7.2} ns | vs_live={:.2}x | vs_match={:.2}x | {win}",
        t_live / t_blood,
        t_match / t_blood,
    );
}

#[inline]
fn exp_s(s: u64) -> Option<u64> {
    if s & !EVERYTHING != 0 { return None; }
    let mut o = s;
    if s & PS_ALL_COMMANDS != 0 { o |= EVERYTHING; }
    if s & PS_ALL_GRAPHICS != 0 { o |= GRAPHICS_ALL; }
    if s & PS_VERTEX_INPUT != 0 { o |= PS_INDEX_INPUT | PS_VERTEX_ATTR_INPUT; }
    if s & PS_PRE_RAST != 0 { o |= PRE_RAST_EXP; }
    if s & PS_ALL_TRANSFER != 0 { o |= TRANSFER_ALL; }
    Some(o)
}

#[inline]
fn exp_a(a: u64) -> Option<u64> {
    if a & !AC_MODELLED != 0 { return None; }
    let mut o = a;
    if a & AC_MEMORY_READ != 0 { o |= AC_READS_MODEL; }
    if a & AC_MEMORY_WRITE != 0 { o |= AC_WRITES_MODEL; }
    if a & AC_SHADER_READ != 0 { o |= AC_SHADER_SAMPLED_READ | AC_SHADER_STORAGE_READ; }
    if a & AC_SHADER_WRITE != 0 { o |= AC_SHADER_STORAGE_WRITE; }
    Some(o)
}

#[inline]
fn strictly_scoped(stages: u64, access: u64) -> Option<u64> {
    if stages & PS_ALL_COMMANDS != 0 || access & (AC_MEMORY_READ | AC_MEMORY_WRITE) != 0 { return None; }
    let exp = exp_s(stages)?;
    let _ = exp_a(access)?;
    let mut out = access;
    if exp & PS_DRAW_INDIRECT == 0 { out &= !AC_INDIRECT_CMD_READ; }
    if exp & PS_INDEX_INPUT == 0 { out &= !AC_INDEX_READ; }
    if exp & PS_VERTEX_ATTR_INPUT == 0 { out &= !AC_VERTEX_ATTR_READ; }
    if exp & PS_COLOR_OUT == 0 { out &= !(AC_COLOR_READ | AC_COLOR_WRITE); }
    if exp & (PS_EARLY_FRAG_TESTS | PS_LATE_FRAG_TESTS) == 0 { out &= !(AC_DS_READ | AC_DS_WRITE); }
    if exp & TRANSFER_ALL == 0 { out &= !(AC_TRANSFER_READ | AC_TRANSFER_WRITE); }
    if exp & PS_FRAGMENT_SHADER == 0 { out &= !AC_INPUT_ATTACH_READ; }
    if exp & PS_COND_RENDERING == 0 { out &= !AC_COND_READ; }
    if exp & SHADER_STAGES == 0 {
        out &= !(AC_UNIFORM_READ | AC_SHADER_READ | AC_SHADER_SAMPLED_READ | AC_SHADER_STORAGE_READ | AC_SHADER_WRITE | AC_SHADER_STORAGE_WRITE);
    }
    Some(out)
}

#[inline]
fn covering_slim(a: u64, b: u64) -> Option<u64> {
    if a == b { return Some(a); }
    let (ea, eb) = (exp_a(a)?, exp_a(b)?);
    if ea == eb { return Some(a | b); }
    if ea & eb == eb && a == AC_SHADER_WRITE && b == AC_SHADER_STORAGE_WRITE { return Some(a); }
    if eb & ea == ea && b == AC_SHADER_WRITE && a == AC_SHADER_STORAGE_WRITE { return Some(b); }
    let sub = |x: u64| x != 0 && (x & !(AC_SHADER_SAMPLED_READ | AC_SHADER_STORAGE_READ)) == 0;
    if a == AC_SHADER_READ && sub(b) { return Some(a); }
    if b == AC_SHADER_READ && sub(a) { return Some(b); }
    None
}

#[inline]
fn can_merge_other_v2(sa: u64, aa: u64, sb: u64, ab: u64) -> bool {
    if sa & PS_ALL_COMMANDS != 0 || sb & PS_ALL_COMMANDS != 0 { return false; }
    let (Some(ea), Some(eb)) = (exp_s(sa), exp_s(sb)) else { return false; };
    let shared = ea & eb;
    if shared != 0 {
        if shared != PS_DRAW_INDIRECT { return false; }
        let (Some(sha), Some(shb)) = (strictly_scoped(shared, aa), strictly_scoped(shared, ab)) else { return false; };
        if sha != shb || sha != AC_INDIRECT_CMD_READ { return false; }
    }
    let u = aa | ab;
    (ea & !eb == 0 || strictly_scoped(sa, u) == Some(aa))
        && (eb & !ea == 0 || strictly_scoped(sb, u) == Some(ab))
}

#[inline(never)]
fn live_translate_full(barriers: &[[u32; 4]]) -> u64 {
    let (mut ss, mut ds, mut sa, mut da) = (0u64, 0u64, 0u64, 0u64);
    let (mut half_reads, mut hs, mut hd, mut ha) = (0u64, 0u64, 0u64, 0u64);
    let (mut any_whole, mut any_half) = (false, false);
    for &[sb, saf, ab, aa] in barriers {
        let sync = |s: u32| -> u64 {
            if s == 0 { return 0; }
            if s & 1 != 0 || s & !0xb7ff != 0 { return PS_ALL_COMMANDS; }
            let mut o = 0u64;
            if s & 0x2 != 0 { o |= PS_ALL_GRAPHICS; }
            if s & 0x4 != 0 { o |= PS_INDEX_INPUT; }
            if s & 0x8 != 0 { o |= PS_VERTEX_ATTR_INPUT | PS_PRE_RAST; }
            if s & 0x10 != 0 { o |= PS_FRAGMENT_SHADER; }
            if s & 0x20 != 0 { o |= PS_EARLY_FRAG_TESTS | PS_LATE_FRAG_TESTS; }
            if s & 0x40 != 0 { o |= PS_COLOR_OUT; }
            if s & 0x80 != 0 { o |= PS_COMPUTE_SHADER; }
            if s & 0x8600 != 0 { o |= PS_ALL_TRANSFER | PS_COMPUTE_SHADER; }
            if s & 0x800 != 0 { o |= PS_DRAW_INDIRECT; }
            if s & 0x1000 != 0 { o |= PS_VERTEX_ATTR_INPUT | PS_PRE_RAST | PS_FRAGMENT_SHADER | PS_COMPUTE_SHADER; }
            if s & 0x2000 != 0 { o |= PS_VERTEX_ATTR_INPUT | PS_PRE_RAST | PS_COMPUTE_SHADER; }
            o
        };
        let acc = |a: u32, src: bool| -> u64 {
            let generic = if src { AC_MEMORY_WRITE } else { AC_MEMORY_READ | AC_MEMORY_WRITE };
            if a == 0x8000_0000 { return 0; }
            if a == 0 { return generic; }
            let mut o = 0u64;
            if a & 0x1 != 0 { o |= AC_VERTEX_ATTR_READ; }
            if a & 0x2 != 0 { o |= AC_UNIFORM_READ; }
            if a & 0x4 != 0 { o |= AC_INDEX_READ; }
            if a & 0x8 != 0 { o |= AC_COLOR_READ | AC_COLOR_WRITE; }
            if a & 0x10 != 0 { o |= AC_SHADER_READ | AC_SHADER_WRITE; }
            if a & 0x20 != 0 { o |= AC_DS_WRITE | AC_DS_READ; }
            if a & 0x40 != 0 { o |= AC_DS_READ; }
            if a & 0x80 != 0 { o |= AC_SHADER_READ; }
            if a & 0x100 != 0 { o |= generic; }
            if a & 0x200 != 0 { o |= AC_INDIRECT_CMD_READ; }
            if a & 0x1400 != 0 { o |= AC_TRANSFER_WRITE; }
            if a & 0x2800 != 0 { o |= AC_TRANSFER_READ; }
            if a & 0x14000 != 0 { o |= AC_MEMORY_READ; }
            if a & 0x8000 != 0 { o |= AC_MEMORY_WRITE; }
            if o == 0 { generic } else if src { o & ALL_WRITES } else { o }
        };
        let (s_b, s_a, va_b, va_a) = (sync(sb), sync(saf), acc(ab, true), acc(aa, false));
        let half = (sb == 0) != (saf == 0);
        let rs = |a: u32| a == 0x8000_0000 || (a != 0 && a & 0x11538 == 0);
        if sb != 0 && saf != 0 && s_b != PS_ALL_COMMANDS && s_a != PS_ALL_COMMANDS && ab != 0 && aa != 0 && ab != 0x8000_0000 && aa != 0x8000_0000 && (ab | aa) & 0x40 == 0 && va_b == 0 && va_a & ALL_WRITES == 0 {
            continue;
        }
        if half && rs(ab) && rs(aa) && (ab | aa) & 0x40 == 0 && aa & 0x200 == 0 && s_b != PS_ALL_COMMANDS && s_a != PS_ALL_COMMANDS && va_b == 0 && va_a & ALL_WRITES == 0 {
            half_reads += 1; hs |= s_b; hd |= s_a; if s_a != 0 { ha |= va_a; } continue;
        }
        any_half |= half;
        any_whole |= sb != 0 && saf != 0;
        ss |= s_b; ds |= s_a;
        if s_b != 0 { sa |= va_b; }
        if s_a != 0 { da |= va_a; }
    }
    let mut half_drop = 0u64;
    if half_reads != 0 {
        if any_whole && !any_half {
        } else if !any_whole && !any_half {
            half_drop = half_reads;
        } else {
            ss |= hs; ds |= hd; da |= ha;
        }
    }
    if ss == 0 || ds == 0 {
        ss = 0; ds = 0; sa = 0; da = 0;
    } else if ss == PS_ALL_COMMANDS && ds == PS_ALL_COMMANDS {
        sa = ALL_WRITES; da = ALL_READS | ALL_WRITES;
    } else {
        let guards = sa != 0 && (ds & (PS_COMPUTE_SHADER | PS_ALL_GRAPHICS | PS_VERTEX_SHADER) != 0 || ss & PS_COMPUTE_SHADER != 0);
        if da & AC_INDIRECT_CMD_READ != 0 || guards {
            ds |= PS_DRAW_INDIRECT; da |= AC_INDIRECT_CMD_READ;
        }
    }
    ss ^ ds ^ sa ^ da ^ half_drop
}

#[inline(never)]
fn live_reduce_mem_full(entries: &[(u64, u64, u64, u64)], out: &mut Vec<(u64, u64, u64, u64)>) -> usize {
    out.clear();
    out.extend(entries.iter().copied().filter(|&(s, d, a, b)| s != 0 || d != 0 || a != 0 || b != 0));
    let mut i = 0;
    while i < out.len() {
        let mut j = i + 1;
        while j < out.len() {
            if out[j].0 == out[i].0 && out[j].1 == out[i].1 {
                out[i].2 |= out[j].2; out[i].3 |= out[j].3; out.remove(j);
            } else { j += 1; }
        }
        i += 1;
    }
    let mut k = 0;
    while k < out.len() {
        let (ks, kd, ka, kb) = out[k];
        let (eks, ekd, eka, ekb) = (exp_s(ks).unwrap(), exp_s(kd).unwrap(), exp_a(ka).unwrap(), exp_a(kb).unwrap());
        let cov = (0..out.len()).any(|j| {
            j != k && (exp_s(out[j].0).unwrap() & eks) == eks && (exp_s(out[j].1).unwrap() & ekd) == ekd
                && (exp_a(out[j].2).unwrap() & eka) == eka && (exp_a(out[j].3).unwrap() & ekb) == ekb
        });
        if cov { out.remove(k); } else { k += 1; }
    }
    // Step 4: merge_memory_same_side_v2_with(..., slim_v2 = true)
    let mut i = 0;
    while i < out.len() {
        let mut j = i + 1;
        while j < out.len() {
            let (is_, id, ia, ib) = out[i];
            let (js, jd, ja, jb) = out[j];
            let merged = if is_ == js {
                covering_slim(ia, ja)
                    .filter(|_| can_merge_other_v2(id, ib, jd, jb))
                    .map(|ca| (is_, id | jd, ca, ib | jb))
            } else { None }
            .or_else(|| if id == jd {
                covering_slim(ib, jb)
                    .filter(|_| can_merge_other_v2(is_, ia, js, ja))
                    .map(|ca| (is_ | js, id, ia | ja, ca))
            } else { None });
            if let Some(m) = merged { out[i] = m; out.remove(j); } else { j += 1; }
        }
        i += 1;
    }
    out.len()
}

#[inline(never)]
fn matched_reduce_mem_full(ss: &mut [u64], ds: &mut [u64], sa: &mut [u64], da: &mut [u64], n: usize, sc: &mut [u64]) -> usize {
    let mut cn = 0usize;
    for i in 0..n {
        if ss[i] == 0 && ds[i] == 0 { continue; }
        let mut found = false;
        for j in 0..cn {
            if ss[j] == ss[i] && ds[j] == ds[i] { sa[j] |= sa[i]; da[j] |= da[i]; found = true; break; }
        }
        if !found { ss[cn] = ss[i]; ds[cn] = ds[i]; sa[cn] = sa[i]; da[cn] = da[i]; cn += 1; }
    }
    let (ods, osa, oda, oal) = (n, n * 2, n * 3, n * 4);
    for i in 0..cn {
        sc[i] = exp_s(ss[i]).unwrap(); sc[ods + i] = exp_s(ds[i]).unwrap(); sc[osa + i] = exp_a(sa[i]).unwrap(); sc[oda + i] = exp_a(da[i]).unwrap(); sc[oal + i] = 1;
    }
    let mut wn = 0usize;
    for k in 0..cn {
        let (es, ed, ea, eb) = (sc[k], sc[ods + k], sc[osa + k], sc[oda + k]);
        let cov = (0..cn).any(|j| j != k && sc[oal + j] != 0 && (sc[j] & es) == es && (sc[ods + j] & ed) == ed && (sc[osa + j] & ea) == ea && (sc[oda + j] & eb) == eb);
        if cov { sc[oal + k] = 0; } else { ss[wn] = ss[k]; ds[wn] = ds[k]; sa[wn] = sa[k]; da[wn] = da[k]; wn += 1; }
    }
    for i in 0..wn { sc[oal + i] = 1; }
    for i in 0..wn {
        if sc[oal + i] == 0 { continue; }
        for j in i + 1..wn {
            if sc[oal + j] == 0 { continue; }
            if ss[i] == ss[j]
                && let Some(ca) = covering_slim(sa[i], sa[j])
                && can_merge_other_v2(ds[i], da[i], ds[j], da[j])
            {
                sa[i] = ca; ds[i] |= ds[j]; da[i] |= da[j]; sc[oal + j] = 0;
            } else if ds[i] == ds[j]
                && let Some(ca) = covering_slim(da[i], da[j])
                && can_merge_other_v2(ss[i], sa[i], ss[j], sa[j])
            {
                da[i] = ca; ss[i] |= ss[j]; sa[i] |= sa[j]; sc[oal + j] = 0;
            }
        }
    }
    let mut fin = 0usize;
    for i in 0..wn {
        if sc[oal + i] != 0 { ss[fin] = ss[i]; ds[fin] = ds[i]; sa[fin] = sa[i]; da[fin] = da[i]; fin += 1; }
    }
    fin
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn live_dedup_images_full(img: &[u64], k0: &[u64], k1: &[u64], k2: &[u64], lqf: &[u64], ss: &[u64], ds: &[u64], sa: &mut [u64], da: &mut [u64], plain: &[u8], n: usize) -> u64 {
    let mut alive = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    for i in 0..n {
        if plain[i] != 0 && sa[i] == 0 && da[i] == 0 && (ss[i] == 0 || ds[i] == 0) {
            alive &= !(1 << i);
        }
    }
    for i in 0..n {
        if alive & (1 << i) == 0 || plain[i] == 0 { continue; }
        for j in i + 1..n {
            if alive & (1 << j) != 0 && plain[j] != 0 && img[j] == img[i] && lqf[j] == lqf[i] && k0[j] == k0[i] && k1[j] == k1[i] && k2[j] == k2[i] && ss[j] == ss[i] && ds[j] == ds[i] {
                sa[i] |= sa[j]; da[i] |= da[j]; alive &= !(1 << j);
            }
        }
    }
    for k in 0..n {
        if alive & (1 << k) == 0 || plain[k] == 0 { continue; }
        let (eks, ekd, eka, ekb) = (exp_s(ss[k]).unwrap(), exp_s(ds[k]).unwrap(), exp_a(sa[k]).unwrap(), exp_a(da[k]).unwrap());
        let cov = (0..n).any(|j| {
            j != k && alive & (1 << j) != 0 && plain[j] != 0 && img[j] == img[k] && lqf[j] == lqf[k] && k0[j] == k0[k] && k1[j] == k1[k] && k2[j] == k2[k]
                && (exp_s(ss[j]).unwrap() & eks) == eks && (exp_s(ds[j]).unwrap() & ekd) == ekd
                && (exp_a(sa[j]).unwrap() & eka) == eka && (exp_a(da[j]).unwrap() & ekb) == ekb
        });
        if cov { alive &= !(1 << k); }
    }
    alive
}

fn main() {
    assert!(vr2::supported(), "AVX2+BMI1+BMI2 required");
    assert_eq!(vr2::anchor(), 0x564b_5245_504c_5932);
    println!("Strict apples-to-apples 3-way core-0 benchmark: vk_replay_v2");

    // 1. translate_enhanced (slim_v2 + sync_none)
    for &len in &[1usize, 4, 16] {
        let batch: Vec<[u32; 4]> = (0..len)
            .map(|i| if i % 4 == 0 { [0x10, 0, 0x80, 0x8000_0000] } else if i % 4 == 1 { [0, 0x80, 0x8000_0000, 0x80] } else if i % 4 == 2 { [0x80, 0x10, 0x80, 0x80] } else { [0x80, 0x80, 0x10, 0x80] })
            .collect();
        let flags = vr2::ENH_FLAG_DROP_CROSS_R2R | vr2::ENH_FLAG_SYNC_NONE | vr2::ENH_FLAG_SLIM_V2;
        bench_alt(
            &format!("translate_enhanced_slim n={len}"),
            200_000 / len.max(1),
            12,
            || live_translate_full(&batch),
            || live_translate_full(&batch),
            || {
                let r = vr2::translate_enhanced(&batch, flags).unwrap();
                let (ss, ds, sa, da) = if r.kind == 0 { (0, 0, 0, 0) } else { (r.src_stage, r.dst_stage, r.src_access, r.dst_access) };
                ss ^ ds ^ sa ^ da ^ r.stats[9]
            },
        );
    }

    // 2. reduce_memory (full pipeline WITH step 4 merge_memory_same_side_v2 + slim_v2)
    let mut sc_b = vr2::ReplayScratch::default();
    let mut sc_m = vec![0u64; 5 * 64];
    let mut out_aos = Vec::with_capacity(64);
    for &len in &[4usize, 8, 16, 24, 32, 64] {
        let entries: Vec<(u64, u64, u64, u64)> = (0..len)
            .map(|i| (
                [PS_COMPUTE_SHADER, PS_ALL_TRANSFER, PS_COLOR_OUT, PS_FRAGMENT_SHADER][i % 4],
                [PS_FRAGMENT_SHADER, PS_COMPUTE_SHADER, PS_DRAW_INDIRECT][i % 3],
                [AC_SHADER_WRITE, AC_SHADER_STORAGE_WRITE, AC_SHADER_READ, AC_TRANSFER_WRITE][i % 4],
                [AC_SHADER_READ, AC_SHADER_SAMPLED_READ, AC_SHADER_STORAGE_READ, AC_INDIRECT_CMD_READ][i % 4],
            ))
            .collect();
        let (ss0, ds0, sa0, da0): (Vec<_>, Vec<_>, Vec<_>, Vec<_>) = {
            let mut a = Vec::new(); let mut b = Vec::new(); let mut c = Vec::new(); let mut d = Vec::new();
            for &(x, y, z, w) in &entries { a.push(x); b.push(y); c.push(z); d.push(w); }
            (a, b, c, d)
        };
        let (mut ss1, mut ds1, mut sa1, mut da1) = (ss0.clone(), ds0.clone(), sa0.clone(), da0.clone());
        let (mut ss2, mut ds2, mut sa2, mut da2) = (ss0.clone(), ds0.clone(), sa0.clone(), da0.clone());
        bench_alt(
            &format!("reduce_memory_slim n={len}"),
            60_000 / len,
            12,
            || live_reduce_mem_full(&entries, &mut out_aos) as u64,
            || { ss1.copy_from_slice(&ss0); ds1.copy_from_slice(&ds0); sa1.copy_from_slice(&sa0); da1.copy_from_slice(&da0); matched_reduce_mem_full(&mut ss1, &mut ds1, &mut sa1, &mut da1, len, &mut sc_m) as u64 },
            || { ss2.copy_from_slice(&ss0); ds2.copy_from_slice(&ds0); sa2.copy_from_slice(&sa0); da2.copy_from_slice(&da0); vr2::reduce_memory(&mut ss2, &mut ds2, &mut sa2, &mut da2, len, 7, &mut sc_b).unwrap().0 as u64 },
        );
    }

    // 3. dedup_images_mixed (exact 320-bit key)
    for &len in &[8usize, 16, 32, 64] {
        let img: Vec<u64> = (0..len).map(|i| 100 + (i as u64 % 6)).collect();
        let k = vec![1u64; len];
        let lqf: Vec<u64> = (0..len).map(|i| (i as u64 % 3) + 1).collect();
        let iss: Vec<u64> = (0..len).map(|i| [PS_COMPUTE_SHADER, PS_COLOR_OUT, PS_FRAGMENT_SHADER][i % 3]).collect();
        let ids: Vec<u64> = (0..len).map(|i| [PS_FRAGMENT_SHADER, PS_COMPUTE_SHADER][i % 2]).collect();
        let sa0: Vec<u64> = (0..len).map(|i| [AC_SHADER_WRITE, AC_SHADER_STORAGE_WRITE][i % 2]).collect();
        let da0: Vec<u64> = (0..len).map(|i| [AC_SHADER_READ, AC_SHADER_SAMPLED_READ][i % 2]).collect();
        let plain = vec![1u8; len];
        let (mut sa1, mut da1) = (sa0.clone(), da0.clone());
        let (mut sa1m, mut da1m) = (sa0.clone(), da0.clone());
        let (mut sa2, mut da2) = (sa0.clone(), da0.clone());
        bench_alt(
            &format!("dedup_images_mixed n={len}"),
            60_000 / len,
            12,
            || { sa1.copy_from_slice(&sa0); da1.copy_from_slice(&da0); live_dedup_images_full(&img, &k, &k, &k, &lqf, &iss, &ids, &mut sa1, &mut da1, &plain, len) },
            || { sa1m.copy_from_slice(&sa0); da1m.copy_from_slice(&da0); live_dedup_images_full(&img, &k, &k, &k, &lqf, &iss, &ids, &mut sa1m, &mut da1m, &plain, len) },
            || { sa2.copy_from_slice(&sa0); da2.copy_from_slice(&da0); vr2::dedup_images_mixed(&img, &k, &k, &k, &lqf, &iss, &ids, &mut sa2, &mut da2, &plain, len).unwrap() },
        );
    }

    // 4. fold_images (full classify/drop/fold including r2r & action write)
    for &(mc, ic) in &[(4usize, 4usize), (8, 8), (16, 16)] {
        let m_ss: Vec<u64> = (0..mc).map(|i| [PS_COMPUTE_SHADER, PS_ALL_TRANSFER, PS_COLOR_OUT, PS_FRAGMENT_SHADER][i % 4]).collect();
        let m_ds: Vec<u64> = (0..mc).map(|i| [PS_FRAGMENT_SHADER, PS_COMPUTE_SHADER][i % 2]).collect();
        let m_sa: Vec<u64> = (0..mc).map(|i| [AC_SHADER_WRITE, AC_TRANSFER_WRITE][i % 2]).collect();
        let m_da: Vec<u64> = (0..mc).map(|i| [AC_SHADER_READ, AC_COLOR_READ][i % 2]).collect();
        let i_ss: Vec<u64> = (0..ic).map(|i| [PS_COMPUTE_SHADER, PS_COLOR_OUT][i % 2]).collect();
        let i_ds: Vec<u64> = (0..ic).map(|i| [PS_FRAGMENT_SHADER, PS_COMPUTE_SHADER][i % 2]).collect();
        let i_sa: Vec<u64> = (0..ic).map(|i| [AC_SHADER_WRITE, AC_COLOR_WRITE][i % 2]).collect();
        let i_da: Vec<u64> = (0..ic).map(|i| [AC_SHADER_READ, AC_SHADER_SAMPLED_READ][i % 2]).collect();
        let i_fl: Vec<u8> = (0..ic).map(|i| if i % 4 == 0 { 3 } else { 1 }).collect();
        let (mut acts_l, mut acts_m, mut acts_b) = (vec![0u8; ic], vec![0u8; ic], vec![0u8; ic]);
        let mut sc_f = vr2::ReplayScratch::default();
        let mut sc_fm = vec![0u64; mc * 4];
        bench_alt(
            &format!("fold_images m={mc} i={ic}"),
            80_000 / ic,
            12,
            || {
                let mut acc = 0u64;
                for i in 0..ic {
                    let (ea, eb) = (exp_a(i_sa[i]).unwrap(), exp_a(i_da[i]).unwrap());
                    if i_sa[i] != 0 && i_da[i] != 0 && (ea & ALL_WRITES) == 0 && (eb & ALL_WRITES) == 0 {
                        acts_l[i] = 0; continue;
                    }
                    let (es, ed) = (exp_s(i_ss[i]).unwrap(), exp_s(i_ds[i]).unwrap());
                    let cov = (0..mc).any(|m| (exp_s(m_ss[m]).unwrap() & es) == es && (exp_s(m_ds[m]).unwrap() & ed) == ed && (exp_a(m_sa[m]).unwrap() & ea) == ea && (exp_a(m_da[m]).unwrap() & eb) == eb);
                    acts_l[i] = if cov { 0 } else if i_fl[i] & 6 != 0 { 2 } else { 3 };
                    acc += u64::from(acts_l[i] >= 2);
                }
                acc
            },
            || {
                for m in 0..mc {
                    sc_fm[m] = exp_s(m_ss[m]).unwrap(); sc_fm[mc + m] = exp_s(m_ds[m]).unwrap(); sc_fm[mc * 2 + m] = exp_a(m_sa[m]).unwrap(); sc_fm[mc * 3 + m] = exp_a(m_da[m]).unwrap();
                }
                let mut acc = 0u64;
                for i in 0..ic {
                    let (ea, eb) = (exp_a(i_sa[i]).unwrap(), exp_a(i_da[i]).unwrap());
                    if i_sa[i] != 0 && i_da[i] != 0 && (ea & ALL_WRITES) == 0 && (eb & ALL_WRITES) == 0 {
                        acts_m[i] = 0; continue;
                    }
                    let (es, ed) = (exp_s(i_ss[i]).unwrap(), exp_s(i_ds[i]).unwrap());
                    let cov = (0..mc).any(|m| (sc_fm[m] & es) == es && (sc_fm[mc + m] & ed) == ed && (sc_fm[mc * 2 + m] & ea) == ea && (sc_fm[mc * 3 + m] & eb) == eb);
                    acts_m[i] = if cov { 0 } else if i_fl[i] & 6 != 0 { 2 } else { 3 };
                    acc += u64::from(acts_m[i] >= 2);
                }
                acc
            },
            || {
                let r = vr2::fold_images(&m_ss, &m_ds, &m_sa, &m_da, mc, &i_ss, &i_ds, &i_sa, &i_da, &i_fl, ic, 3, &mut sc_f, &mut acts_b).unwrap();
                (r.att_count + r.non_att_count) as u64
            },
        );
    }
}
