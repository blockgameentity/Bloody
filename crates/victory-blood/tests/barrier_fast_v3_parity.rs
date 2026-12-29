//! Exhaustive + randomized parity tests and pinned-core Rust-vs-Blood benchmarks
//! for `victory_blood::barrier_fast_v3` (W10-03).

use victory_blood::barrier_fast_v3 as bf3;
use victory_blood::barrier_v2 as bv2;
use victory_blood::cmd_replay as cr;

const COLS: usize = 12;
const ALL_COLS: u16 = (1 << COLS) - 1;
const AS_WRITER: u8 = 12;
const VIRTUAL: u8 = 13;
const IND: u16 = 1 << 0;
const VS: u16 = 1 << 3;
const EARLY: u16 = 1 << 4;
const FS: u16 = 1 << 5;
const LATE: u16 = 1 << 6;
const COLOR: u16 = 1 << 7;
const CS: u16 = 1 << 8;
const PRE: u16 = 1 << 9;
const XFER: u16 = 1 << 10;
const OTHER: u16 = 1 << 11;
const AVAIL: u32 = 12;
const VIS: u32 = 24;
const MAX_EPOCHS: usize = 4;

const PS_DRAW_INDIRECT: u64 = 0x2;
const PS_VERTEX_INPUT: u64 = 0x4;
const PS_VERTEX_SHADER: u64 = 0x8;
const PS_TESS_CONTROL: u64 = 0x10;
const PS_TESS_EVAL: u64 = 0x20;
const PS_GEOMETRY_SHADER: u64 = 0x40;
const PS_FRAGMENT_SHADER: u64 = 0x80;
const PS_EARLY_FRAG_TESTS: u64 = 0x100;
const PS_LATE_FRAG_TESTS: u64 = 0x200;
const PS_COLOR_OUT: u64 = 0x400;
const PS_COMPUTE_SHADER: u64 = 0x800;
const PS_ALL_TRANSFER: u64 = 0x1000;
const PS_ALL_GRAPHICS: u64 = 0x8000;
const PS_ALL_COMMANDS: u64 = 0x1_0000;
const PS_COND_RENDERING: u64 = 0x4_0000;
const PS_TASK_SHADER: u64 = 0x8_0000;
const PS_MESH_SHADER: u64 = 0x10_0000;
const PS_RAY_TRACING: u64 = 0x20_0000;
const PS_FSR_ATTACHMENT: u64 = 0x40_0000;
const PS_TRANSFORM_FEEDBACK: u64 = 0x100_0000;
const PS_AS_BUILD: u64 = 0x200_0000;
const PS_AS_COPY: u64 = 0x1000_0000;
const PS_COPY: u64 = 0x1_0000_0000;
const PS_RESOLVE: u64 = 0x2_0000_0000;
const PS_BLIT: u64 = 0x4_0000_0000;
const PS_CLEAR: u64 = 0x8_0000_0000;
const PS_INDEX_INPUT: u64 = 0x10_0000_0000;
const PS_VERTEX_ATTR_INPUT: u64 = 0x20_0000_0000;
const PS_PRE_RAST: u64 = 0x40_0000_0000;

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

const PAIRS: [(u16, u64); 39] = [
    (VS, AC_UNIFORM_READ), (VS, AC_SHADER_SAMPLED_READ), (VS, AC_SHADER_STORAGE_READ), (VS, AC_SHADER_STORAGE_WRITE),
    (PRE, AC_UNIFORM_READ), (PRE, AC_SHADER_SAMPLED_READ), (PRE, AC_SHADER_STORAGE_READ), (PRE, AC_SHADER_STORAGE_WRITE),
    (FS, AC_UNIFORM_READ), (FS, AC_SHADER_SAMPLED_READ), (FS, AC_SHADER_STORAGE_READ), (FS, AC_SHADER_STORAGE_WRITE),
    (CS, AC_UNIFORM_READ), (CS, AC_SHADER_SAMPLED_READ), (CS, AC_SHADER_STORAGE_READ), (CS, AC_SHADER_STORAGE_WRITE),
    (IND, AC_INDIRECT_CMD_READ), (1 << 1, AC_INDEX_READ), (1 << 2, AC_VERTEX_ATTR_READ),
    (EARLY, AC_DS_READ), (EARLY, AC_DS_WRITE), (LATE, AC_DS_READ), (LATE, AC_DS_WRITE),
    (COLOR, AC_COLOR_READ), (COLOR, AC_COLOR_WRITE),
    (XFER, AC_TRANSFER_READ), (XFER, AC_TRANSFER_WRITE),
    (FS, AC_INPUT_ATTACH_READ),
    (VS, AC_AS_READ), (FS, AC_AS_READ), (CS, AC_AS_READ),
    (OTHER, AC_UNIFORM_READ), (OTHER, AC_SHADER_SAMPLED_READ), (OTHER, AC_SHADER_STORAGE_READ), (OTHER, AC_SHADER_STORAGE_WRITE),
    (OTHER, AC_AS_READ), (OTHER, AC_AS_WRITE), (OTHER, AC_COND_READ), (OTHER, AC_INDIRECT_CMD_READ),
];

const PAIRS_OF: [u64; COLS] = {
    let mut out = [0u64; COLS];
    let mut i = 0;
    while i < PAIRS.len() {
        out[PAIRS[i].0.trailing_zeros() as usize] |= 1 << (i as u32 + VIS);
        i += 1;
    }
    out
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

fn ref_col(p: u8) -> u16 {
    if p >= VIRTUAL { 0 } else if p == AS_WRITER { OTHER } else { 1u16 << p }
}
fn ref_dbit(p: u8) -> u16 {
    if p <= AS_WRITER { 1u16 << p } else { 0 }
}
fn ref_pack_meta(p: u8) -> u64 {
    cr::pack_meta(ref_col(p), ref_dbit(p), p)
}
fn ref_global(st: u64, p: u8, se: u16, de: u16, wr: u16, vis: u64) -> u64 {
    let exec = (se as u64) & (ref_col(p) as u64 | st) != 0;
    let direct = p < VIRTUAL && (wr & (1 << p)) != 0;
    let avail = direct || ((se as u64) & (st >> AVAIL) != 0);
    let mut out = 0u64;
    if exec { out |= de as u64; }
    if avail { out |= ((de as u64) << AVAIL) | vis; }
    out
}

fn ref_dedup(soa: &mut [u64; cr::SOA_LEN], n: usize) -> usize {
    let mut seen = [[0u64; MAX_EPOCHS]; AS_WRITER as usize + 1];
    let mut len = [0usize; AS_WRITER as usize + 1];
    let mut w = 0usize;
    for i in 0..n {
        let st = soa[i];
        let meta = soa[cr::SOA_META_OFF + i];
        let p = ((meta >> 32) & 0xff) as usize;
        let mut keep = true;
        if p < len.len() {
            let cnt = len[p];
            if seen[p][..cnt].contains(&st) {
                keep = false;
            } else if cnt < MAX_EPOCHS {
                seen[p][cnt] = st;
                len[p] = cnt + 1;
            }
        }
        if keep {
            soa[w] = st;
            soa[cr::SOA_META_OFF + w] = meta;
            w += 1;
        }
    }
    w
}

fn ref_flush_batch(soa: &mut [u64; cr::SOA_LEN], n: usize, batch: &[(u64, u64)]) -> usize {
    let mut changed = false;
    for i in 0..n {
        let st = soa[i];
        let p = ((soa[cr::SOA_META_OFF + i] >> 32) & 0xff) as u8;
        let mut add = 0u64;
        for &(dp, dv) in batch {
            let se = (dp & 0xffff) as u16;
            let de = ((dp >> 16) & 0xffff) as u16;
            let wr = ((dp >> 32) & 0xffff) as u16;
            add |= ref_global(st, p, se, de, wr, dv);
        }
        changed |= (add & !st) != 0;
        soa[i] = st | add;
    }
    if changed { ref_dedup(soa, n) } else { n }
}

fn ref_later_back(
    ev_kind: &[u8],
    ev_arg: &[u64],
    deps_packed: &[u64],
    deps_vis: &[u64],
    with_images: bool,
) -> (Vec<(u32, u32)>, Vec<u16>, u64) {
    let mut at_out = Vec::new();
    let mut cols_out = vec![0u16; deps_packed.len()];
    let mut cov_src = [0u16; COLS];
    let mut cov_wr = [0u16; COLS];
    let mut cov_vis = [0u64; COLS];
    let mut live = 0u16;
    let mut preserved = 0u64;
    let mut at = ev_kind.len();
    let mut end = deps_packed.len();
    while at > 0 {
        if ev_kind[at - 1] != 2 {
            live &= !(ev_arg[at - 1] as u16 & ALL_COLS);
            at -= 1;
            continue;
        }
        let from = ev_kind[..at].iter().rposition(|&k| k == 1).map_or(0, |i| i + 1);
        let group_end = end;
        let mut outer = live;
        for p in (from..at).rev() {
            if ev_kind[p] != 2 {
                outer &= !(ev_arg[p] as u16 & ALL_COLS);
            } else {
                let cmd = ev_arg[p] as u32;
                let first = (ev_arg[p] >> 32) as u32;
                at_out.push((cmd, first));
                for di in first as usize..end {
                    let dp = deps_packed[di];
                    if dp == bf3::DEP_NONE || (with_images && (dp & bf3::DEP_IMG_TAG) != 0) || ((dp >> 48) & 1) == 0 {
                        continue;
                    }
                    let d_se = (dp & 0xffff) as u16;
                    let d_de = ((dp >> 16) & 0xffff) as u16;
                    let d_wr = ((dp >> 32) & 0xffff) as u16;
                    let d_v = deps_vis[di];
                    let mut m = outer & d_de;
                    let mut acc = 0u16;
                    while m != 0 {
                        let c = m.trailing_zeros() as usize;
                        m &= m - 1;
                        if (d_se & !cov_src[c]) == 0 && (d_wr & !cov_wr[c]) == 0 && (d_v & PAIRS_OF[c] & !cov_vis[c]) == 0 {
                            acc |= 1 << c;
                        }
                    }
                    cols_out[di] = acc;
                }
                end = first as usize;
            }
        }
        let mut upto = group_end;
        for p in (from..at).rev() {
            if ev_kind[p] != 2 {
                live &= !(ev_arg[p] as u16 & ALL_COLS);
            } else {
                let first = (ev_arg[p] >> 32) as usize;
                for di in first..upto {
                    let dp = deps_packed[di];
                    if dp == bf3::DEP_NONE || (with_images && (dp & bf3::DEP_IMG_TAG) != 0) {
                        continue;
                    }
                    let d_se = (dp & 0xffff) as u16;
                    let d_de = ((dp >> 16) & 0xffff) as u16;
                    let d_wr = ((dp >> 32) & 0xffff) as u16;
                    let d_v = deps_vis[di];
                    let mut m = d_de;
                    while m != 0 {
                        let c = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let holds = (d_se & !cov_src[c]) == 0 && (d_wr & !cov_wr[c]) == 0 && (d_v & PAIRS_OF[c] & !cov_vis[c]) == 0;
                        if (live & (1 << c)) == 0 || !holds {
                            cov_src[c] = d_se;
                            cov_wr[c] = d_wr;
                            cov_vis[c] = d_v;
                        }
                    }
                    live |= d_de;
                }
                upto = first;
            }
        }
        if with_images {
            for &dp in &deps_packed[end..group_end] {
                if dp == bf3::DEP_NONE {
                    live = 0;
                    break;
                } else if (dp & bf3::DEP_IMG_TAG) != 0 {
                    let kept = live & !(dp as u16);
                    if kept != 0 { preserved += 1; }
                    live = kept;
                } else if ((dp >> 48) & 1) != 0 {
                    let d_se = (dp & 0xffff) as u16;
                    let d_wr = ((dp >> 32) & 0xffff) as u16;
                    let mut m = live & d_se;
                    while m != 0 {
                        let c = m.trailing_zeros() as usize;
                        m &= m - 1;
                        cov_src[c] &= d_se;
                        cov_wr[c] &= d_wr;
                    }
                } else {
                    live = 0;
                    break;
                }
            }
        } else {
            if deps_packed[end..group_end].iter().any(|&dp| dp == bf3::DEP_NONE || ((dp >> 48) & 1) == 0) {
                live = 0;
            }
            for &dp in &deps_packed[end..group_end] {
                if dp != bf3::DEP_NONE {
                    let d_se = (dp & 0xffff) as u16;
                    let d_wr = ((dp >> 32) & 0xffff) as u16;
                    let mut m = live & d_se;
                    while m != 0 {
                        let c = m.trailing_zeros() as usize;
                        m &= m - 1;
                        cov_src[c] &= d_se;
                        cov_wr[c] &= d_wr;
                    }
                }
            }
        }
        at = from;
    }
    at_out.reverse();
    (at_out, cols_out, preserved)
}

fn ref_ranges_intersect(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let ae = a[i].0.saturating_add(a[i].1);
        let be = b[j].0.saturating_add(b[j].1);
        if a[i].1 != 0 && b[j].1 != 0 && a[i].0 < be && b[j].0 < ae {
            return true;
        }
        if ae <= be { i += 1; } else { j += 1; }
    }
    false
}

fn ref_ranges_cover(sup: &[(u64, u64)], sub: &[(u64, u64)]) -> bool {
    let mut i = 0;
    for &(bs, bl) in sub {
        if bl == 0 { continue; }
        let be = bs.saturating_add(bl);
        while i < sup.len() && sup[i].0.saturating_add(sup[i].1) <= bs { i += 1; }
        if i >= sup.len() || sup[i].0 > bs || sup[i].0.saturating_add(sup[i].1) < be {
            return false;
        }
    }
    true
}

fn ref_ranges_merge(a: &[(u64, u64)], b: &[(u64, u64)], cap: usize) -> Option<Vec<(u64, u64)>> {
    let mut v = Vec::with_capacity(a.len() + b.len());
    v.extend(a.iter().copied().filter(|r| r.1 != 0));
    v.extend(b.iter().copied().filter(|r| r.1 != 0));
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (s, l) in v {
        let e = s.saturating_add(l);
        if let Some(last) = out.last_mut() {
            let le = last.0.saturating_add(last.1);
            if s <= le {
                last.1 = e.max(le) - last.0;
                continue;
            }
        }
        out.push((s, e - s));
    }
    (out.len() <= cap).then_some(out)
}

fn gen_sorted_ranges(rng: &mut Rng, n: usize, max_base: u64, allow_zero: bool) -> Vec<(u64, u64)> {
    let mut out = Vec::with_capacity(n);
    let mut cur = rng.next() % (max_base / 4 + 1);
    for _ in 0..n {
        let gap = 1 + (rng.next() % 128);
        let len = if allow_zero && (rng.next() & 7) == 0 { 0 } else { 1 + (rng.next() % 64) };
        cur = cur.saturating_add(gap);
        if cur == u64::MAX { break; }
        out.push((cur, len));
        cur = cur.saturating_add(len);
    }
    out
}

fn ref_drop_split_begins(v: &mut Vec<[u32; 4]>) {
    const SPLIT: u32 = 0x8000_0000;
    const NO_ACCESS: u32 = 0x8000_0000;
    v.retain(|&[sb, sa, _, aa]| !(sa == SPLIT && sb != SPLIT && aa != NO_ACCESS));
}

#[test]
fn env_parse_matches_spec() {
    assert!(bf3::parse_enabled(None));
    assert!(bf3::parse_enabled(Some("1")));
    assert!(bf3::parse_enabled(Some("true")));
    assert!(!bf3::parse_enabled(Some("0")));
    assert!(!bf3::parse_enabled(Some("off")));
    assert!(!bf3::parse_enabled(Some("false")));
    assert!(!bf3::parse_enabled(Some("  FALSE ")));
    if bf3::supported() {
        assert_ne!(bf3::anchor(), 0);
    }
}

#[test]
fn ledger_dedup_and_flush_parity() {
    if !bf3::supported() { return; }
    let mut rng = Rng(0xbf3_d3d0_0001);
    for &n in &[0usize, 1, 2, 3, 4, 5, 7, 13, 25, 32, 48, 64] {
        for _ in 0..80 {
            let mut soa_r = [0u64; cr::SOA_LEN];
            let pool: [u64; 3] = [0, rng.next() & 0x00ff_ffff, rng.next() & 0x0fff_ffff];
            for i in 0..n {
                let p = (rng.next() % 18) as u8;
                let st = pool[rng.range(pool.len())];
                soa_r[i] = st;
                soa_r[cr::SOA_META_OFF + i] = ref_pack_meta(p);
            }
            let mut soa_b = soa_r;
            let nr = ref_dedup(&mut soa_r, n);
            let nb = bf3::ledger_dedup(&mut soa_b, n);
            assert_eq!(nr, nb, "dedup len mismatch n={n}");
            assert_eq!(&soa_r[..nr], &soa_b[..nb]);
            assert_eq!(&soa_r[cr::SOA_META_OFF..cr::SOA_META_OFF + nr], &soa_b[cr::SOA_META_OFF..cr::SOA_META_OFF + nb]);

            // Flush single + batch parity.
            for &bn in &[0usize, 1, 2, 4, 8] {
                let mut b_soa = Vec::with_capacity(bn * 2);
                let mut b_pairs = Vec::with_capacity(bn);
                for _ in 0..bn {
                    let se = (rng.next() as u16) & ALL_COLS;
                    let de = (rng.next() as u16) & ALL_COLS;
                    let wr = (rng.next() as u16) & 0x1fff;
                    let dv = (rng.next() & !0xff_ffff) & 0x7fff_ffff_ffff_ffff;
                    let dp = cr::pack_dep(se, de, wr, 0);
                    b_soa.push(dp);
                    b_soa.push(dv);
                    b_pairs.push((dp, dv));
                }
                let mut sr = soa_r;
                let mut sb = soa_r;
                let lr = ref_flush_batch(&mut sr, nr, &b_pairs);
                let lb = bf3::ledger_flush_batch_dedup(&mut sb, nr, &b_soa, bn).unwrap();
                assert_eq!(lr, lb, "flush_batch len n={n} bn={bn}");
                assert_eq!(&sr[..lr], &sb[..lb]);
                if bn == 1 {
                    let mut s1 = soa_r;
                    let l1 = bf3::ledger_flush_single_dedup(&mut s1, nr, b_pairs[0].0, b_pairs[0].1);
                    assert_eq!(lr, l1);
                    assert_eq!(&sr[..lr], &s1[..l1]);
                }
            }
        }
    }
}

#[test]
fn later_back_and_images_parity() {
    if !bf3::supported() { return; }
    let mut rng = Rng(0xbf3_1a7e_0002);
    for &ev_n in &[1usize, 2, 15, 31, 32, 33, 63, 64, 65, 97, 256, 512] {
        for &with_images in &[false, true] {
            for trial in 0..20 {
                let mut ev_kind = Vec::with_capacity(ev_n);
                let mut ev_arg = Vec::with_capacity(ev_n);
                let mut deps_packed = Vec::new();
                let mut deps_vis = Vec::new();
                let mut cmd = 10u32;
                for i in 0..ev_n {
                    let r = rng.range(10);
                    if (trial == 0 && i == ev_n / 3) || r < 2 {
                        ev_kind.push(1);
                        ev_arg.push(rng.next() & (ALL_COLS as u64));
                    } else if r < 5 {
                        ev_kind.push(0);
                        ev_arg.push(rng.next() & (ALL_COLS as u64));
                    } else {
                        let first = deps_packed.len() as u32;
                        let cnt = 1 + rng.range(4);
                        for _ in 0..cnt {
                            let dr = rng.range(10);
                            if dr == 0 {
                                deps_packed.push(bf3::DEP_NONE);
                                deps_vis.push(0);
                            } else if with_images && dr <= 2 {
                                deps_packed.push(bv2::pack_image_dep((rng.next() as u16) & ALL_COLS));
                                deps_vis.push(0);
                            } else {
                                let se = (rng.next() as u16) & ALL_COLS;
                                let de = (rng.next() as u16) & ALL_COLS;
                                let wr = (rng.next() as u16) & 0x1fff;
                                let exact = (rng.next() & 3) != 0;
                                deps_packed.push(bv2::pack_global_dep(se, de, wr, exact));
                                deps_vis.push((rng.next() & !0xff_ffff) & 0x7fff_ffff_ffff_ffff);
                            }
                        }
                        ev_kind.push(2);
                        ev_arg.push((cmd as u64) | ((first as u64) << 32));
                        cmd += 1;
                    }
                }
                let deps_n = deps_packed.len();
                let (ref_at, ref_cols, ref_pres) = ref_later_back(&ev_kind, &ev_arg, &deps_packed, &deps_vis, with_images);
                let mut oc = vec![0u32; ev_n];
                let mut of = vec![0u32; ev_n];
                let mut ocols = vec![0xffffu16; deps_n];
                if with_images {
                    let (cnt, pres) = bf3::later_back_images(&ev_kind, &ev_arg, ev_n, &deps_packed, &deps_vis, deps_n, &mut oc, &mut of, &mut ocols).unwrap();
                    let got_at: Vec<(u32, u32)> = (0..cnt).map(|i| (oc[i], of[i])).collect();
                    assert_eq!(ref_at, got_at, "later_back_images at ev_n={ev_n}");
                    assert_eq!(ref_cols, ocols, "later_back_images cols ev_n={ev_n}");
                    assert_eq!(ref_pres, pres, "later_back_images preserved ev_n={ev_n}");
                } else {
                    let cnt = bf3::later_back(&ev_kind, &ev_arg, ev_n, &deps_packed, &deps_vis, deps_n, &mut oc, &mut of, &mut ocols).unwrap();
                    let got_at: Vec<(u32, u32)> = (0..cnt).map(|i| (oc[i], of[i])).collect();
                    assert_eq!(ref_at, got_at, "later_back at ev_n={ev_n}");
                    assert_eq!(ref_cols, ocols, "later_back cols ev_n={ev_n}");
                }
            }
        }
    }
}

#[test]
fn lower_batch_matches_barrier_v2_exactly() {
    if !bf3::supported() || !bv2::supported() { return; }
    let stages = [
        0u64, PS_DRAW_INDIRECT, PS_VERTEX_INPUT, PS_VERTEX_SHADER, PS_TESS_CONTROL, PS_TESS_EVAL,
        PS_GEOMETRY_SHADER, PS_FRAGMENT_SHADER, PS_EARLY_FRAG_TESTS, PS_LATE_FRAG_TESTS,
        PS_COLOR_OUT, PS_COMPUTE_SHADER, PS_ALL_TRANSFER, PS_ALL_GRAPHICS, PS_ALL_COMMANDS,
        PS_COND_RENDERING, PS_TASK_SHADER, PS_MESH_SHADER, PS_RAY_TRACING, PS_FSR_ATTACHMENT,
        PS_TRANSFORM_FEEDBACK, PS_AS_BUILD, PS_AS_COPY, PS_COPY, PS_RESOLVE, PS_BLIT, PS_CLEAR,
        PS_INDEX_INPUT, PS_VERTEX_ATTR_INPUT, PS_PRE_RAST, 1u64 << 63,
    ];
    let accesses = [
        0u64, AC_INDIRECT_CMD_READ, AC_INDEX_READ, AC_VERTEX_ATTR_READ, AC_UNIFORM_READ,
        AC_INPUT_ATTACH_READ, AC_SHADER_READ, AC_SHADER_WRITE, AC_COLOR_READ, AC_COLOR_WRITE,
        AC_DS_READ, AC_DS_WRITE, AC_TRANSFER_READ, AC_TRANSFER_WRITE, AC_MEMORY_READ,
        AC_MEMORY_WRITE, AC_COND_READ, AC_AS_READ, AC_AS_WRITE, AC_SHADER_SAMPLED_READ,
        AC_SHADER_STORAGE_READ, AC_SHADER_STORAGE_WRITE, 1u64 << 62,
    ];
    let mut rng = Rng(0xbf3_109e_0003);
    for &n in &[0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 63, 64, 257] {
        let mut ss = Vec::with_capacity(n);
        let mut ds = Vec::with_capacity(n);
        let mut sa = Vec::with_capacity(n);
        let mut da = Vec::with_capacity(n);
        for _ in 0..n {
            ss.push(stages[rng.range(stages.len())] | stages[rng.range(stages.len())]);
            ds.push(stages[rng.range(stages.len())] | stages[rng.range(stages.len())]);
            sa.push(accesses[rng.range(accesses.len())] | accesses[rng.range(accesses.len())]);
            da.push(accesses[rng.range(accesses.len())] | accesses[rng.range(accesses.len())]);
        }
        for &eg in &[false, true] {
            let (mut p2, mut v2, mut m2) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
            let (mut p3, mut v3, mut m3) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
            assert!(bv2::lower_batch(&ss, &ds, &sa, &da, eg, &mut p2, &mut v2, &mut m2));
            assert!(bf3::lower_batch(&ss, &ds, &sa, &da, eg, &mut p3, &mut v3, &mut m3));
            assert_eq!(p2, p3, "lower_batch packed n={n} eg={eg}");
            assert_eq!(v2, v3, "lower_batch vis n={n} eg={eg}");
            assert_eq!(m2, m3, "lower_batch meta n={n} eg={eg}");
        }
    }
}

#[test]
fn ranges_aos_parity() {
    if !bf3::supported() { return; }
    let mut rng = Rng(0xbf3_2a9e_0004);
    for &na in &[0usize, 1, 2, 3, 4, 7, 8, 16, 64, 128] {
        for &nb in &[0usize, 1, 2, 3, 4, 7, 8, 16, 64, 128] {
            let a = gen_sorted_ranges(&mut rng, na, 8192, true);
            let b = gen_sorted_ranges(&mut rng, nb, 8192, true);
            assert_eq!(ref_ranges_intersect(&a, &b), bf3::ranges_intersect_aos(&a, &b), "intersect na={na} nb={nb}");
            assert_eq!(ref_ranges_cover(&a, &b), bf3::ranges_cover_aos(&a, &b), "cover na={na} nb={nb}");
            let mut out = vec![(0u64, 0u64); na + nb + 1];
            let mr = ref_ranges_merge(&a, &b, out.len());
            let mb = bf3::ranges_merge_aos(&a, &b, &mut out);
            assert_eq!(mr.as_ref().map(|v| v.len()), mb, "merge len na={na} nb={nb}");
            if let (Some(v), Some(len)) = (mr, mb) {
                assert_eq!(&v[..], &out[..len], "merge out na={na} nb={nb}");
            }
            // Test tight cap overflow.
            if na + nb > 0 {
                let cap = (na + nb) / 2;
                let mut small = vec![(0u64, 0u64); cap];
                assert_eq!(
                    ref_ranges_merge(&a, &b, cap).map(|v| v.len()),
                    bf3::ranges_merge_aos(&a, &b, &mut small),
                );
            }
        }
    }
    // Disjoint append / prepend + saturating end.
    let a = vec![(10, 5), (30, 5), (50, 5), (70, 5)];
    let b = vec![(100, 10), (200, 10), (u64::MAX - 5, 100)];
    let mut out = vec![(0u64, 0u64); 16];
    assert!(!bf3::ranges_intersect_aos(&a, &b));
    assert_eq!(bf3::ranges_merge_aos(&a, &b, &mut out), Some(7));
    assert_eq!(bf3::ranges_merge_aos(&b, &a, &mut out), Some(7));
    assert!(bf3::ranges_cover_aos(&b, &[(u64::MAX - 5, 5), (u64::MAX - 1, 10)]));
}

#[test]
fn drop_split_begins_parity() {
    if !bf3::supported() { return; }
    let vals = [0u32, 1, 0x8000_0000, 0x8000_0001];
    let mut rng = Rng(0xbf3_5b17_0005);
    for &n in &[0usize, 1, 2, 3, 4, 5, 15, 16, 17, 63, 64, 256, 512] {
        for _ in 0..40 {
            let mut v: Vec<[u32; 4]> = (0..n)
                .map(|_| [
                    vals[rng.range(4)],
                    vals[rng.range(4)],
                    vals[rng.range(4)],
                    vals[rng.range(4)],
                ])
                .collect();
            let mut vr = v.clone();
            ref_drop_split_begins(&mut vr);
            let kept = bf3::drop_split_begins(&mut v).unwrap();
            v.truncate(kept);
            assert_eq!(vr, v, "drop_split_begins n={n}");
        }
    }
}

#[test]
#[ignore]
fn bench_barrier_fast_v3_vs_rust() {
    if !bf3::supported() { return; }
    use std::hint::black_box;
    use std::time::Instant;
    let mut rng = Rng(0xbf3_be4c_0006);

    // 1. lower_batch (n = 16, 64, 256, 512)
    let stages = [PS_COMPUTE_SHADER, PS_ALL_GRAPHICS, PS_ALL_COMMANDS, PS_FRAGMENT_SHADER, PS_ALL_TRANSFER, PS_PRE_RAST];
    let accesses = [AC_SHADER_WRITE, AC_SHADER_READ, AC_MEMORY_WRITE | AC_MEMORY_READ, AC_TRANSFER_WRITE, AC_COLOR_WRITE];
    for &n in &[16usize, 64, 256, 512] {
        let ss: Vec<u64> = (0..n).map(|_| stages[rng.range(stages.len())]).collect();
        let ds: Vec<u64> = (0..n).map(|_| stages[rng.range(stages.len())]).collect();
        let sa: Vec<u64> = (0..n).map(|_| accesses[rng.range(accesses.len())]).collect();
        let da: Vec<u64> = (0..n).map(|_| accesses[rng.range(accesses.len())]).collect();
        let (mut p2, mut v2, mut m2) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
        let (mut p3, mut v3, mut m3) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
        let iters = 20_000u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(bv2::lower_batch(black_box(&ss), black_box(&ds), black_box(&sa), black_box(&da), true, &mut p2, &mut v2, &mut m2));
        }
        let dt_v2 = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(bf3::lower_batch(black_box(&ss), black_box(&ds), black_box(&sa), black_box(&da), true, &mut p3, &mut v3, &mut m3));
        }
        let dt_v3 = t1.elapsed().as_secs_f64() * 1e9 / iters as f64;
        println!("lower_batch n={n:3}: bv2={dt_v2:7.1} ns  bf3={dt_v3:7.1} ns  ratio={:.2}x", dt_v2 / dt_v3);
    }

    // 2. ledger_flush_batch_dedup (bn = 1, 2, 4, 8; n = 25)
    let mut base_soa = [0u64; cr::SOA_LEN];
    for i in 0..25 {
        base_soa[i] = if i >= 13 { (1 << (i - 13)) | (1 << (i - 13 + 12)) } else { 0 };
        base_soa[cr::SOA_META_OFF + i] = ref_pack_meta(i as u8);
    }
    for &bn in &[1usize, 2, 4, 8] {
        let mut b_pairs = Vec::new();
        let mut b_soa = Vec::new();
        for _ in 0..bn {
            let dp = cr::pack_dep(CS | FS, CS | FS | COLOR, CS, 0);
            let dv = 1u64 << 37;
            b_pairs.push((dp, dv));
            b_soa.push(dp);
            b_soa.push(dv);
        }
        let iters = 100_000u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut s = base_soa;
            black_box(ref_flush_batch(black_box(&mut s), 25, black_box(&b_pairs)));
        }
        let dt_r = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters {
            let mut s = base_soa;
            black_box(bf3::ledger_flush_batch_dedup(black_box(&mut s), 25, black_box(&b_soa), bn));
        }
        let dt_b = t1.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let mut dt_cr = 0.0;
        if bn == 1 {
            let t2 = Instant::now();
            for _ in 0..iters {
                let mut s = base_soa;
                black_box(cr::ledger_flush_single_dedup(black_box(&mut s), 25, b_pairs[0].0, b_pairs[0].1));
            }
            dt_cr = t2.elapsed().as_secs_f64() * 1e9 / iters as f64;
        }
        println!("ledger_flush bn={bn}: rust={dt_r:6.1} ns  bf3={dt_b:6.1} ns  cr={dt_cr:6.1} ns  bf3/rust={:.2}x", dt_r / dt_b);
    }

    // 3. later_back (ev_n = 32, 128, 512)
    for &ev_n in &[32usize, 128, 512] {
        let mut ev_kind = Vec::new();
        let mut ev_arg = Vec::new();
        let mut dp = Vec::new();
        let mut dv = Vec::new();
        for i in 0..ev_n {
            if i % 16 == 0 { ev_kind.push(1); ev_arg.push(CS as u64); }
            else if i % 2 == 0 { ev_kind.push(0); ev_arg.push(FS as u64); }
            else {
                let first = dp.len() as u32;
                dp.push(bv2::pack_global_dep(CS | FS, CS | FS, CS, true));
                dv.push(1u64 << 37);
                ev_kind.push(2);
                ev_arg.push((i as u64) | ((first as u64) << 32));
            }
        }
        let deps_n = dp.len();
        let (mut oc, mut of, mut ocols) = (vec![0u32; ev_n], vec![0u32; ev_n], vec![0u16; deps_n]);
        let iters = 20_000u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(ref_later_back(&ev_kind, &ev_arg, &dp, &dv, false));
        }
        let dt_r = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(cr::later_back(&ev_kind, &ev_arg, ev_n, &dp, &dv, deps_n, &mut oc, &mut of, &mut ocols));
        }
        let dt_cr = t1.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t2 = Instant::now();
        for _ in 0..iters {
            black_box(bf3::later_back(&ev_kind, &ev_arg, ev_n, &dp, &dv, deps_n, &mut oc, &mut of, &mut ocols));
        }
        let dt_v3 = t2.elapsed().as_secs_f64() * 1e9 / iters as f64;
        println!("later_back ev_n={ev_n:3}: rust={dt_r:7.1} ns  cr={dt_cr:7.1} ns  bf3={dt_v3:7.1} ns  bf3/rust={:.2}x  bf3/cr={:.2}x", dt_r / dt_v3, dt_cr / dt_v3);
    }

    // 4. ranges_intersect / cover / merge (direct AoS vs Rust vs SoA unpack)
    for &(na, nb) in &[(1usize, 64usize), (2, 128), (16, 16), (64, 64), (128, 128), (256, 256)] {
        let a = gen_sorted_ranges(&mut rng, na, 65536, false);
        let b = gen_sorted_ranges(&mut rng, nb, 65536, false);
        let mut out = vec![(0u64, 0u64); na + nb];
        let iters = 50_000u32;
        let t0 = Instant::now();
        for _ in 0..iters { black_box(ref_ranges_intersect(black_box(&a), black_box(&b))); }
        let dt_ri = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters { black_box(bf3::ranges_intersect_aos(black_box(&a), black_box(&b))); }
        let dt_bi = t1.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t2 = Instant::now();
        for _ in 0..iters { black_box(bv2::ranges_intersect_aos(black_box(&a), black_box(&b))); }
        let dt_v2i = t2.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t3 = Instant::now();
        for _ in 0..iters { black_box(bf3::ranges_merge_aos(black_box(&a), black_box(&b), &mut out)); }
        let dt_bm = t3.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t4 = Instant::now();
        for _ in 0..iters { black_box(bv2::ranges_merge_aos(black_box(&a), black_box(&b), &mut out)); }
        let dt_v2m = t4.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t5 = Instant::now();
        for _ in 0..iters { black_box(ref_ranges_cover(black_box(&b), black_box(&a))); }
        let dt_rc = t5.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t6 = Instant::now();
        for _ in 0..iters { black_box(bf3::ranges_cover_aos(black_box(&b), black_box(&a))); }
        let dt_bc = t6.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t7 = Instant::now();
        for _ in 0..iters { black_box(bv2::ranges_cover_aos(black_box(&b), black_box(&a))); }
        let dt_v2c = t7.elapsed().as_secs_f64() * 1e9 / iters as f64;
        println!("ranges ({na:3},{nb:3}): isect r={dt_ri:5.1} v2={dt_v2i:5.1} v3={dt_bi:5.1} ({:.1}x) | cover r={dt_rc:5.1} v2={dt_v2c:5.1} v3={dt_bc:5.1} ({:.1}x) | merge v2={dt_v2m:6.1} v3={dt_bm:6.1}", dt_ri / dt_bi, dt_rc / dt_bc);
    }

    // 5. drop_split_begins
    for &n in &[16usize, 64, 256, 512] {
        let base: Vec<[u32; 4]> = (0..n).map(|i| if i % 8 == 0 { [1, 0x8000_0000, 0, 1] } else { [1, 2, 3, 4] }).collect();
        let iters = 50_000u32;
        let t0 = Instant::now();
        for _ in 0..iters { let mut v = base.clone(); ref_drop_split_begins(&mut v); black_box(v.len()); }
        let dt_r = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters { let mut v = base.clone(); black_box(bf3::drop_split_begins(&mut v)); }
        let dt_b = t1.elapsed().as_secs_f64() * 1e9 / iters as f64;
        println!("drop_split_begins n={n:3}: rust={dt_r:6.1} ns  bf3={dt_b:6.1} ns  ratio={:.2}x", dt_r / dt_b);
    }
}
