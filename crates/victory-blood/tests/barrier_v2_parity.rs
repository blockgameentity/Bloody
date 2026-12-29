//! Exhaustive, randomized, and edge-case parity tests for `blood/kernels/barrier_v2.blood`.

use victory_blood::barrier_v2 as bv2;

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

const PRE_RAST_EXP: u64 = PS_VERTEX_SHADER | PS_TESS_CONTROL | PS_TESS_EVAL | PS_GEOMETRY_SHADER | PS_TASK_SHADER | PS_MESH_SHADER;
const TRANSFER_ALL: u64 = PS_ALL_TRANSFER | PS_COPY | PS_RESOLVE | PS_BLIT | PS_CLEAR;
const GRAPHICS_ALL: u64 =
    PS_DRAW_INDIRECT | PS_VERTEX_INPUT | PS_INDEX_INPUT | PS_VERTEX_ATTR_INPUT | PRE_RAST_EXP | PS_PRE_RAST
    | PS_FRAGMENT_SHADER | PS_EARLY_FRAG_TESTS | PS_LATE_FRAG_TESTS | PS_COLOR_OUT
    | PS_COND_RENDERING | PS_TRANSFORM_FEEDBACK | PS_FSR_ATTACHMENT | PS_ALL_GRAPHICS;
const EVERYTHING: u64 = GRAPHICS_ALL | TRANSFER_ALL | PS_COMPUTE_SHADER | PS_AS_BUILD | PS_AS_COPY | PS_RAY_TRACING | PS_ALL_COMMANDS;

const GFX_EXT_BITS: u64 = PS_COND_RENDERING | PS_TRANSFORM_FEEDBACK | PS_FSR_ATTACHMENT;
const RT_AS_BITS: u64 = PS_AS_BUILD | PS_AS_COPY | PS_RAY_TRACING;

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

const READS_MODEL: u64 =
    AC_INDIRECT_CMD_READ | AC_INDEX_READ | AC_VERTEX_ATTR_READ | AC_UNIFORM_READ
    | AC_INPUT_ATTACH_READ | AC_SHADER_READ | AC_SHADER_SAMPLED_READ | AC_SHADER_STORAGE_READ
    | AC_COLOR_READ | AC_DS_READ | AC_TRANSFER_READ | AC_COND_READ | AC_AS_READ | AC_MEMORY_READ;
const WRITES_MODEL: u64 =
    AC_SHADER_WRITE | AC_SHADER_STORAGE_WRITE | AC_COLOR_WRITE | AC_DS_WRITE
    | AC_TRANSFER_WRITE | AC_AS_WRITE | AC_MEMORY_WRITE;
const MODELLED_ACCESS: u64 = READS_MODEL | WRITES_MODEL;

const COL_STAGES: [u64; 12] = [
    PS_DRAW_INDIRECT,
    PS_INDEX_INPUT,
    PS_VERTEX_ATTR_INPUT,
    PS_VERTEX_SHADER,
    PS_EARLY_FRAG_TESTS,
    PS_FRAGMENT_SHADER,
    PS_LATE_FRAG_TESTS,
    PS_COLOR_OUT,
    PS_COMPUTE_SHADER,
    PS_TESS_CONTROL | PS_TESS_EVAL | PS_GEOMETRY_SHADER | PS_TASK_SHADER | PS_MESH_SHADER,
    PS_COPY | PS_RESOLVE | PS_BLIT | PS_CLEAR,
    RT_AS_BITS | GFX_EXT_BITS,
];

const PAIRS: [(u16, u64); 39] = [
    (1 << 3, AC_UNIFORM_READ), (1 << 3, AC_SHADER_SAMPLED_READ), (1 << 3, AC_SHADER_STORAGE_READ), (1 << 3, AC_SHADER_STORAGE_WRITE),
    (1 << 9, AC_UNIFORM_READ), (1 << 9, AC_SHADER_SAMPLED_READ), (1 << 9, AC_SHADER_STORAGE_READ), (1 << 9, AC_SHADER_STORAGE_WRITE),
    (1 << 5, AC_UNIFORM_READ), (1 << 5, AC_SHADER_SAMPLED_READ), (1 << 5, AC_SHADER_STORAGE_READ), (1 << 5, AC_SHADER_STORAGE_WRITE),
    (1 << 8, AC_UNIFORM_READ), (1 << 8, AC_SHADER_SAMPLED_READ), (1 << 8, AC_SHADER_STORAGE_READ), (1 << 8, AC_SHADER_STORAGE_WRITE),
    (1 << 0, AC_INDIRECT_CMD_READ), (1 << 1, AC_INDEX_READ), (1 << 2, AC_VERTEX_ATTR_READ),
    (1 << 4, AC_DS_READ), (1 << 4, AC_DS_WRITE), (1 << 6, AC_DS_READ), (1 << 6, AC_DS_WRITE),
    (1 << 7, AC_COLOR_READ), (1 << 7, AC_COLOR_WRITE),
    (1 << 10, AC_TRANSFER_READ), (1 << 10, AC_TRANSFER_WRITE),
    (1 << 5, AC_INPUT_ATTACH_READ),
    (1 << 3, AC_AS_READ), (1 << 5, AC_AS_READ), (1 << 8, AC_AS_READ),
    (1 << 11, AC_UNIFORM_READ), (1 << 11, AC_SHADER_SAMPLED_READ), (1 << 11, AC_SHADER_STORAGE_READ), (1 << 11, AC_SHADER_STORAGE_WRITE),
    (1 << 11, AC_AS_READ), (1 << 11, AC_AS_WRITE), (1 << 11, AC_COND_READ), (1 << 11, AC_INDIRECT_CMD_READ),
];

const PAIRS_OF: [u64; 12] = {
    let mut out = [0u64; 12];
    let mut i = 0;
    while i < PAIRS.len() {
        out[PAIRS[i].0.trailing_zeros() as usize] |= 1u64 << (i as u32 + 24);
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
}

fn ref_expand_stages(s: u64) -> Option<u64> {
    if s & !EVERYTHING != 0 { return None; }
    let mut o = s;
    if s & PS_ALL_COMMANDS != 0 { o |= EVERYTHING; }
    if s & PS_ALL_GRAPHICS != 0 { o |= GRAPHICS_ALL; }
    if s & PS_VERTEX_INPUT != 0 { o |= PS_INDEX_INPUT | PS_VERTEX_ATTR_INPUT; }
    if s & PS_PRE_RAST != 0 { o |= PRE_RAST_EXP; }
    if s & PS_ALL_TRANSFER != 0 { o |= TRANSFER_ALL; }
    Some(o)
}

fn ref_expand_access(a: u64) -> Option<u64> {
    if a & !MODELLED_ACCESS != 0 { return None; }
    let mut o = a;
    if a & AC_MEMORY_READ != 0 { o |= READS_MODEL; }
    if a & AC_MEMORY_WRITE != 0 { o |= WRITES_MODEL; }
    if a & AC_SHADER_READ != 0 { o |= AC_SHADER_SAMPLED_READ | AC_SHADER_STORAGE_READ; }
    if a & AC_SHADER_WRITE != 0 { o |= AC_SHADER_STORAGE_WRITE; }
    Some(o)
}

fn ref_earlier_cols(c: u16) -> u16 {
    let pipe = c & 0xff;
    let mut out = c;
    if pipe != 0 { out |= (1u16 << (16 - pipe.leading_zeros())) - 1; }
    if c & (1 << 8) != 0 { out |= 1 << 0; }
    out
}

fn ref_later_cols(c: u16) -> u16 {
    let pipe = c & 0xff;
    let mut out = c;
    if pipe != 0 { out |= 0xff & !((1u16 << pipe.trailing_zeros()) - 1); }
    if c & (1 << 0) != 0 { out |= 1 << 8; }
    out
}

fn ref_lower(src: u64, dst: u64, sa_in: u64, da_in: u64, exact_gfx: bool) -> Option<(u64, u64, u64)> {
    let cols_for = |st: u64| -> Option<(u16, u16)> {
        let e = ref_expand_stages(st)?;
        let mask_gfx_ext = exact_gfx
            && (e & GFX_EXT_BITS == 0 || e & GFX_EXT_BITS == GFX_EXT_BITS)
            && (e & RT_AS_BITS == 0 || e & RT_AS_BITS == RT_AS_BITS);
        let te = if mask_gfx_ext { e & !GFX_EXT_BITS } else { e };
        let (mut full, mut touched) = (0u16, 0u16);
        for (i, &c) in COL_STAGES.iter().enumerate() {
            if e & c == c { full |= 1 << i; }
            if te & c != 0 { touched |= 1 << i; }
        }
        Some((full, touched))
    };
    let ((s, st), (d, dt)) = (cols_for(src)?, cols_for(dst)?);
    let (sa, da) = (ref_expand_access(sa_in)?, ref_expand_access(da_in)?);
    let mut writes = 0u16;
    if sa & AC_SHADER_STORAGE_WRITE != 0 { writes |= s & ((1 << 3) | (1 << 9) | (1 << 5) | (1 << 8) | (1 << 11)); }
    if sa & AC_COLOR_WRITE != 0 { writes |= s & (1 << 7); }
    if sa & AC_DS_WRITE != 0 { writes |= s & ((1 << 4) | (1 << 6)); }
    if sa & AC_TRANSFER_WRITE != 0 { writes |= s & (1 << 10); }
    if sa & AC_AS_WRITE != 0 && s & (1 << 11) != 0 { writes |= 1 << 12; }
    let exact = s == st && d == dt;
    let se = ref_earlier_cols(s);
    let de = ref_later_cols(d);
    let mut vis = 0u64;
    for (i, &(c, a)) in PAIRS.iter().enumerate() {
        if d & c != 0 && da & a == a { vis |= 1u64 << i; }
    }
    vis <<= 24;
    let fuzzy = ref_later_cols(if s == st { dt & !d } else { dt });
    let packed = bv2::pack_global_dep(se, de, writes, exact);
    let meta = (s as u64) | ((d as u64) << 16) | ((fuzzy as u64) << 32);
    Some((packed, vis, meta))
}

#[derive(Clone, Copy)]
enum RefDep {
    Global { se: u16, de: u16, wr: u16, vis: u64, exact: bool },
    Image(u16),
    Opaque,
}

#[derive(Clone, Copy, Default)]
struct Cover { src: u16, writes: u16, vis: u64 }
impl Cover {
    fn holds(&self, se: u16, wr: u16, vis: u64, c: usize) -> bool {
        se & !self.src == 0 && wr & !self.writes == 0 && vis & PAIRS_OF[c] & !self.vis == 0
    }
}

fn ref_later_back_images(events: &[(u8, u64)], deps: &[RefDep]) -> (Vec<(u32, u32)>, Vec<u16>, u64) {
    let mut out_at = Vec::new();
    let mut out_cols = vec![0u16; deps.len()];
    let (mut covers, mut live) = ([Cover::default(); 12], 0u16);
    let mut preserved = 0u64;
    let (mut at, mut end) = (events.len(), deps.len());
    while at > 0 {
        if events[at - 1].0 != 2 {
            live &= !(events[at - 1].1 as u16);
            at -= 1;
            continue;
        }
        let from = events[..at].iter().rposition(|e| e.0 == 1).map_or(0, |i| i + 1);
        let (group_end, mut outer) = (end, live);
        for &(k, arg) in events[from..at].iter().rev() {
            if k != 2 {
                outer &= !(arg as u16);
            } else {
                let cmd = (arg & 0xffff_ffff) as u32;
                let first = (arg >> 32) as u32;
                out_at.push((cmd, first));
                for (d, col) in deps[first as usize..end].iter().zip(&mut out_cols[first as usize..]) {
                    if let RefDep::Global { se, de, wr, vis, exact: true } = *d {
                        let mut m = outer & de;
                        let mut acc = 0u16;
                        while m != 0 {
                            let c = m.trailing_zeros() as usize;
                            m &= m - 1;
                            if c < 12 && covers[c].holds(se, wr, vis, c) { acc |= 1 << c; }
                        }
                        *col = acc;
                    }
                }
                end = first as usize;
            }
        }
        let mut upto = group_end;
        for &(k, arg) in events[from..at].iter().rev() {
            if k != 2 {
                live &= !(arg as u16);
            } else {
                let first = (arg >> 32) as usize;
                for d in &deps[first..upto] {
                    if let RefDep::Global { se, de, wr, vis, .. } = *d {
                        let mut m = de;
                        while m != 0 {
                            let c = m.trailing_zeros() as usize;
                            m &= m - 1;
                            if c < 12 && (live & (1 << c) == 0 || !covers[c].holds(se, wr, vis, c)) {
                                covers[c] = Cover { src: se, writes: wr, vis };
                            }
                        }
                        live |= de;
                    }
                }
                upto = first;
            }
        }
        for d in &deps[end..group_end] {
            match *d {
                RefDep::Global { se, wr, exact: true, .. } => {
                    let mut m = live & se;
                    while m != 0 {
                        let c = m.trailing_zeros() as usize;
                        m &= m - 1;
                        if c < 12 { covers[c].src &= se; covers[c].writes &= wr; }
                    }
                }
                RefDep::Image(src_exec) => {
                    let kept = live & !src_exec;
                    if kept != 0 { preserved += 1; }
                    live = kept;
                }
                RefDep::Global { exact: false, .. } | RefDep::Opaque => {
                    live = 0;
                    break;
                }
            }
        }
        at = from;
    }
    out_at.reverse();
    (out_at, out_cols, preserved)
}

#[test]
fn bv2_anchor_and_later_back_images_parity() {
    assert_eq!(bv2::anchor(), 0x4241_5252_5632_0001);
    let mut rng = Rng(0xb100_d714_cafe_1234);
    for _ in 0..1500 {
        let mut events: Vec<(u8, u64)> = Vec::new();
        let mut deps: Vec<RefDep> = Vec::new();
        let n_steps = (rng.next() % 28) + 1;
        for cmd_id in 0..n_steps as u32 {
            let roll = rng.next() % 10;
            if roll < 4 {
                let cols = rng.next() & 0xfff;
                let parts = u8::from(rng.next().is_multiple_of(3));
                events.push((parts, cols));
            } else {
                let first = deps.len() as u32;
                let cnt = ((rng.next() % 4) + 1) as usize;
                for _ in 0..cnt {
                    match rng.next() % 6 {
                        0..=2 => {
                            let se = (rng.next() & 0xfff) as u16;
                            let de = (rng.next() & 0xfff) as u16;
                            let wr = (rng.next() & 0x1fff) as u16;
                            let vis = (rng.next() & 0x007f_ffff_ffff) << 24;
                            let exact = !rng.next().is_multiple_of(5);
                            deps.push(RefDep::Global { se, de, wr, vis, exact });
                        }
                        3..=4 => {
                            deps.push(RefDep::Image((rng.next() & 0xfff) as u16));
                        }
                        _ => deps.push(RefDep::Opaque),
                    }
                }
                events.push((2, (cmd_id as u64) | ((first as u64) << 32)));
            }
        }
        let (ref_at, ref_cols, ref_pres) = ref_later_back_images(&events, &deps);
        let ev_kind: Vec<u8> = events.iter().map(|e| e.0).collect();
        let ev_arg: Vec<u64> = events.iter().map(|e| e.1).collect();
        let deps_packed: Vec<u64> = deps.iter().map(|d| match *d {
            RefDep::Global { se, de, wr, exact, .. } => bv2::pack_global_dep(se, de, wr, exact),
            RefDep::Image(se) => bv2::pack_image_dep(se),
            RefDep::Opaque => bv2::DEP_NONE,
        }).collect();
        let deps_vis: Vec<u64> = deps.iter().map(|d| match *d {
            RefDep::Global { vis, .. } => vis,
            _ => 0,
        }).collect();
        let mut out_cmd = vec![0u32; events.len()];
        let mut out_first = vec![0u32; events.len()];
        let mut out_cols = vec![0u16; deps.len().max(1)];
        let (cnt, pres) = bv2::later_back_images(
            &ev_kind, &ev_arg, events.len(),
            &deps_packed, &deps_vis, deps.len(),
            &mut out_cmd, &mut out_first, &mut out_cols,
        ).unwrap();
        let got_at: Vec<(u32, u32)> = (0..cnt).map(|i| (out_cmd[i], out_first[i])).collect();
        assert_eq!(got_at, ref_at);
        assert_eq!(&out_cols[..deps.len()], &ref_cols[..]);
        assert_eq!(pres, ref_pres);
    }
}

#[test]
fn bv2_lower_batch_exhaustive_and_random_parity() {
    let stage_samples: &[u64] = &[
        0, PS_DRAW_INDIRECT, PS_VERTEX_INPUT, PS_INDEX_INPUT, PS_VERTEX_ATTR_INPUT,
        PS_VERTEX_SHADER, PS_PRE_RAST, PS_FRAGMENT_SHADER, PS_EARLY_FRAG_TESTS,
        PS_LATE_FRAG_TESTS, PS_COLOR_OUT, PS_COMPUTE_SHADER, PS_ALL_TRANSFER,
        PS_COPY, PS_ALL_GRAPHICS, PS_ALL_COMMANDS, PS_COND_RENDERING,
        PS_RAY_TRACING, PS_AS_BUILD, 1u64 << 63,
        PS_VERTEX_SHADER | PS_FRAGMENT_SHADER | PS_COMPUTE_SHADER,
        PS_ALL_GRAPHICS | PS_COMPUTE_SHADER | PS_ALL_TRANSFER,
        GFX_EXT_BITS, RT_AS_BITS,
    ];
    let access_samples: &[u64] = &[
        0, AC_INDIRECT_CMD_READ, AC_SHADER_READ, AC_SHADER_WRITE,
        AC_SHADER_SAMPLED_READ | AC_SHADER_STORAGE_READ, AC_SHADER_STORAGE_WRITE,
        AC_COLOR_READ | AC_COLOR_WRITE, AC_DS_READ | AC_DS_WRITE,
        AC_TRANSFER_READ | AC_TRANSFER_WRITE, AC_AS_READ | AC_AS_WRITE,
        AC_MEMORY_READ, AC_MEMORY_WRITE, AC_MEMORY_READ | AC_MEMORY_WRITE,
        AC_INPUT_ATTACH_READ | AC_COND_READ, 1u64 << 62,
    ];
    let mut ss = Vec::new();
    let mut ds = Vec::new();
    let mut sa = Vec::new();
    let mut da = Vec::new();
    let mut rng = Rng(0x5eed_cafe_beef_0001);
    for &s in stage_samples {
        for &d in stage_samples {
            ss.push(s); ds.push(d);
            sa.push(access_samples[(rng.next() as usize) % access_samples.len()]);
            da.push(access_samples[(rng.next() as usize) % access_samples.len()]);
        }
    }
    for _ in 0..1000 {
        let pick_s = |r: &mut Rng| stage_samples[(r.next() as usize) % stage_samples.len()] | stage_samples[(r.next() as usize) % stage_samples.len()];
        let pick_a = |r: &mut Rng| access_samples[(r.next() as usize) % access_samples.len()] | access_samples[(r.next() as usize) % access_samples.len()];
        ss.push(pick_s(&mut rng)); ds.push(pick_s(&mut rng));
        sa.push(pick_a(&mut rng)); da.push(pick_a(&mut rng));
    }
    let n = ss.len();
    for exact_gfx in [false, true] {
        let mut op = vec![0u64; n];
        let mut ov = vec![0u64; n];
        let mut om = vec![0u64; n];
        assert!(bv2::lower_batch(&ss, &ds, &sa, &da, exact_gfx, &mut op, &mut ov, &mut om));
        for i in 0..n {
            match ref_lower(ss[i], ds[i], sa[i], da[i], exact_gfx) {
                Some((rp, rv, rm)) => assert_eq!((op[i], ov[i], om[i]), (rp, rv, rm), "exact_gfx={exact_gfx} i={i}"),
                None => assert_eq!((op[i], ov[i], om[i]), (bv2::DEP_NONE, 0, 0), "exact_gfx={exact_gfx} i={i}"),
            }
        }
    }
}

fn gen_sorted_disjoint(rng: &mut Rng, count: usize) -> Vec<(u64, u64)> {
    let mut out = Vec::with_capacity(count);
    let mut cur = rng.next() % 50;
    for _ in 0..count {
        let gap = (rng.next() % 30) + 1;
        let len = (rng.next() % 40) + 1;
        cur = cur.saturating_add(gap);
        out.push((cur, len));
        cur = cur.saturating_add(len);
    }
    out
}

fn ref_intersect(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    a.iter().any(|&(as_, al)| al > 0 && b.iter().any(|&(bs, bl)| bl > 0 && as_ < bs.saturating_add(bl) && bs < as_.saturating_add(al)))
}

fn ref_cover(sup: &[(u64, u64)], sub: &[(u64, u64)]) -> bool {
    sub.iter().all(|&(bs, bl)| bl == 0 || sup.iter().any(|&(ss, sl)| sl > 0 && ss <= bs && ss.saturating_add(sl) >= bs.saturating_add(bl)))
}

fn ref_merge(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = a.iter().chain(b).copied().filter(|r| r.1 != 0).collect();
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (s, l) in v {
        let e = s.saturating_add(l);
        if let Some(last) = out.last_mut()
            && s <= last.0.saturating_add(last.1)
        {
            let end = e.max(last.0.saturating_add(last.1));
            last.1 = end - last.0;
        } else {
            out.push((s, e - s));
        }
    }
    out
}

#[test]
fn bv2_ranges_aos_parity_and_edge_cases() {
    // Edge cases: empty, zero-len, touching, saturating u64::MAX
    assert!(!bv2::ranges_intersect_aos(&[], &[(0, 10)]));
    assert!(!bv2::ranges_intersect_aos(&[(10, 10)], &[(20, 10)]));
    assert!(bv2::ranges_intersect_aos(&[(10, 11)], &[(20, 10)]));
    assert!(bv2::ranges_intersect_aos(&[(u64::MAX - 5, 100)], &[(u64::MAX - 1, 10)]));
    assert!(!bv2::ranges_intersect_aos(&[(u64::MAX - 10, 5)], &[(u64::MAX - 5, 100)]));

    assert!(bv2::ranges_cover_aos(&[], &[]));
    assert!(bv2::ranges_cover_aos(&[], &[(10, 0)]));
    assert!(!bv2::ranges_cover_aos(&[], &[(10, 1)]));
    assert!(bv2::ranges_cover_aos(&[(u64::MAX - 10, 100)], &[(u64::MAX - 5, 50)]));

    let mut out = [(0u64, 0u64); 64];
    assert_eq!(bv2::ranges_merge_aos(&[(0, 10)], &[(10, 10)], &mut out), Some(1));
    assert_eq!(out[0], (0, 20));
    assert_eq!(bv2::ranges_merge_aos(&[(0, 5), (10, 5)], &[(20, 5)], &mut out[..2]), None);

    let mut rng = Rng(0x7a9e_1234_5678_abcd);
    let mut buf = vec![0u64; 512];
    for _ in 0..1500 {
        let na = (rng.next() % 24) as usize;
        let nb = (rng.next() % 24) as usize;
        let a = gen_sorted_disjoint(&mut rng, na);
        let b = gen_sorted_disjoint(&mut rng, nb);
        assert_eq!(bv2::ranges_intersect_aos(&a, &b), ref_intersect(&a, &b));
        assert_eq!(bv2::ranges_cover_aos(&a, &b), ref_cover(&a, &b));
        let expected = ref_merge(&a, &b);
        let mut out_pairs = vec![(0u64, 0u64); na + nb + 1];
        let got = bv2::ranges_merge_aos(&a, &b, &mut out_pairs).unwrap();
        assert_eq!(&out_pairs[..got], &expected[..]);
        buf[0] ^= got as u64;
    }
    let _ = buf[0];
}

#[test]
fn bv2_barriers_disjoint_images_parity() {
    let mut rng = Rng(0xdead_beef_1234_0007);
    let sizes = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64];
    for &pn in &sizes {
        for &nn in &sizes {
            let prev: Vec<u64> = (0..pn).map(|i| 1000 + i as u64).collect();
            let mut next: Vec<u64> = (0..nn).map(|i| 5000 + i as u64).collect();
            assert!(bv2::barriers_disjoint_images(&prev, &next));
            if pn > 0 && nn > 0 {
                let pi = (rng.next() as usize) % pn;
                let ni = (rng.next() as usize) % nn;
                next[ni] = prev[pi];
                assert!(!bv2::barriers_disjoint_images(&prev, &next));
            }
        }
    }
}

fn ref_stage_covers(sup: u64, sub: u64) -> bool {
    sup & sub == sub || matches!((ref_expand_stages(sup), ref_expand_stages(sub)), (Some(a), Some(b)) if a & b == b)
}

fn ref_access_covers(sup: u64, sub: u64) -> bool {
    sup & sub == sub || matches!((ref_expand_access(sup), ref_expand_access(sub)), (Some(a), Some(b)) if a & b == b)
}

fn ref_earlier_stage(s: u64) -> u64 {
    let order = [PS_DRAW_INDIRECT, PS_INDEX_INPUT, PS_VERTEX_ATTR_INPUT, PS_VERTEX_SHADER, PS_EARLY_FRAG_TESTS, PS_FRAGMENT_SHADER, PS_LATE_FRAG_TESTS, PS_COLOR_OUT];
    let mut o = s;
    if let Some(last) = order.iter().rposition(|&b| s & b == b) {
        for &b in &order[..last] { o |= b; }
    }
    if s & PS_COMPUTE_SHADER != 0 { o |= PS_DRAW_INDIRECT; }
    o
}

fn ref_later_stage(s: u64) -> u64 {
    let order = [PS_DRAW_INDIRECT, PS_INDEX_INPUT, PS_VERTEX_ATTR_INPUT, PS_VERTEX_SHADER, PS_EARLY_FRAG_TESTS, PS_FRAGMENT_SHADER, PS_LATE_FRAG_TESTS, PS_COLOR_OUT];
    let mut o = s;
    if let Some(first) = order.iter().position(|&b| s & b == b) {
        for &b in &order[first + 1..] { o |= b; }
    }
    if s & PS_DRAW_INDIRECT != 0 { o |= PS_COMPUTE_SHADER; }
    o
}

#[allow(clippy::too_many_arguments)]
fn ref_dedup_mixed(
    img: &[u64], k0: &[u64], k1: &[u64], k2: &[u64], lqf: &[u64],
    ss: &[u64], ds: &[u64], sa: &mut [u64], da: &mut [u64], plain: &[u8],
) -> u64 {
    let n = img.len();
    let mut alive = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    for i in 0..n {
        if plain[i] != 0 && sa[i] == 0 && da[i] == 0 && (ss[i] == 0 || ds[i] == 0) {
            alive &= !(1u64 << i);
        }
    }
    for i in 0..n {
        if plain[i] == 0 || alive & (1u64 << i) == 0 { continue; }
        for j in (i + 1)..n {
            if plain[j] != 0 && alive & (1u64 << j) != 0
                && img[i] == img[j] && k0[i] == k0[j] && k1[i] == k1[j] && k2[i] == k2[j] && lqf[i] == lqf[j]
                && ss[i] == ss[j] && ds[i] == ds[j]
            {
                sa[i] |= sa[j]; da[i] |= da[j]; alive &= !(1u64 << j);
            }
        }
    }
    for k in 0..n {
        if plain[k] == 0 || alive & (1u64 << k) == 0 { continue; }
        let exec = sa[k] == 0 && da[k] == 0;
        let hit = (0..n).any(|j| {
            j != k && plain[j] != 0 && alive & (1u64 << j) != 0
                && img[j] == img[k] && k0[j] == k0[k] && k1[j] == k1[k] && k2[j] == k2[k] && lqf[j] == lqf[k]
                && if exec {
                    matches!((ref_expand_stages(ss[j]), ref_expand_stages(ds[j]), ref_expand_stages(ss[k]), ref_expand_stages(ds[k])),
                        (Some(a), Some(b), Some(c), Some(d)) if ref_earlier_stage(a) & c == c && ref_later_stage(b) & d == d)
                } else {
                    ref_stage_covers(ss[j], ss[k]) && ref_stage_covers(ds[j], ds[k])
                        && ref_access_covers(sa[j], sa[k]) && ref_access_covers(da[j], da[k])
                }
        });
        if hit { alive &= !(1u64 << k); }
    }
    alive
}

#[test]
fn bv2_dedup_images_mixed_parity() {
    let stages = [0, PS_COMPUTE_SHADER, PS_FRAGMENT_SHADER, PS_COLOR_OUT, PS_ALL_GRAPHICS, PS_ALL_COMMANDS, PS_ALL_TRANSFER];
    let accesses = [0, AC_SHADER_READ, AC_SHADER_WRITE, AC_SHADER_SAMPLED_READ, AC_SHADER_STORAGE_WRITE, AC_COLOR_WRITE, AC_MEMORY_READ | AC_MEMORY_WRITE];
    let mut rng = Rng(0xc0de_1234_babe_0042);
    for case in 0..500usize {
        let n = if case < 64 { case + 1 } else { ((rng.next() % 64) + 1) as usize };
        let img: Vec<u64> = (0..n).map(|_| 100 + (rng.next() % 4)).collect();
        let k0: Vec<u64> = (0..n).map(|_| rng.next() % 2).collect();
        let k1: Vec<u64> = (0..n).map(|_| rng.next() % 2).collect();
        let k2: Vec<u64> = (0..n).map(|_| rng.next() % 2).collect();
        let lqf: Vec<u64> = (0..n).map(|_| rng.next() % 3).collect();
        let ss: Vec<u64> = (0..n).map(|_| stages[(rng.next() as usize) % stages.len()]).collect();
        let ds: Vec<u64> = (0..n).map(|_| stages[(rng.next() as usize) % stages.len()]).collect();
        let sa0: Vec<u64> = (0..n).map(|_| accesses[(rng.next() as usize) % accesses.len()]).collect();
        let da0: Vec<u64> = (0..n).map(|_| accesses[(rng.next() as usize) % accesses.len()]).collect();
        let plain: Vec<u8> = (0..n).map(|_| u8::from(!rng.next().is_multiple_of(5))).collect();
        let (mut sa_b, mut da_b) = (sa0.clone(), da0.clone());
        let (mut sa_r, mut da_r) = (sa0.clone(), da0.clone());
        let kb = bv2::dedup_images_mixed(&img, &k0, &k1, &k2, &lqf, &ss, &ds, &mut sa_b, &mut da_b, &plain, n).unwrap();
        let kr = ref_dedup_mixed(&img, &k0, &k1, &k2, &lqf, &ss, &ds, &mut sa_r, &mut da_r, &plain);
        assert_eq!(kb, kr, "case={case} n={n}");
        for i in 0..n {
            if kb & (1u64 << i) != 0 {
                assert_eq!((sa_b[i], da_b[i]), (sa_r[i], da_r[i]), "case={case} i={i}");
            }
        }
    }
}

fn matched_intersect_aos(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    let (na, nb) = (a.len(), b.len());
    if na == 0 || nb == 0 { return false; }
    let a_max = a[na - 1].0.saturating_add(a[na - 1].1);
    let b_max = b[nb - 1].0.saturating_add(b[nb - 1].1);
    if a[0].0 >= b_max || b[0].0 >= a_max { return false; }
    let (mut i, mut j) = (0usize, 0usize);
    while i < na && j < nb {
        let (as_, al) = a[i];
        let (bs, bl) = b[j];
        let ae = as_.saturating_add(al);
        let be = bs.saturating_add(bl);
        if al != 0 && bl != 0 && as_ < be && bs < ae { return true; }
        let adv = usize::from(ae <= be);
        i += adv;
        j += 1 - adv;
    }
    false
}

fn orig_intersect_aos(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (as_, al) = a[i];
        let (bs, bl) = b[j];
        let ae = as_.saturating_add(al);
        let be = bs.saturating_add(bl);
        if al > 0 && bl > 0 && as_ < be && bs < ae { return true; }
        if ae <= be { i += 1; } else { j += 1; }
    }
    false
}

fn matched_cover_aos(sup: &[(u64, u64)], sub: &[(u64, u64)]) -> bool {
    let mut i = 0usize;
    for &(bs, bl) in sub {
        if bl == 0 { continue; }
        let be = bs.saturating_add(bl);
        while i < sup.len() && sup[i].0.saturating_add(sup[i].1) <= bs { i += 1; }
        if i >= sup.len() || sup[i].0 > bs || sup[i].0.saturating_add(sup[i].1) < be { return false; }
    }
    true
}

fn matched_merge_aos(a: &[(u64, u64)], b: &[(u64, u64)], out: &mut [(u64, u64)]) -> Option<usize> {
    let (mut ia, mut ib, mut n) = (0usize, 0usize, 0usize);
    let (mut have, mut cs, mut ce) = (false, 0u64, 0u64);
    while ia < a.len() || ib < b.len() {
        let take_a = if ia < a.len() && ib < b.len() { a[ia].0 <= b[ib].0 } else { ia < a.len() };
        let (ns, nl) = if take_a { let r = a[ia]; ia += 1; r } else { let r = b[ib]; ib += 1; r };
        if nl == 0 { continue; }
        let ne = ns.saturating_add(nl);
        if !have { cs = ns; ce = ne; have = true; }
        else if ns <= ce { ce = ce.max(ne); }
        else {
            if n >= out.len() { return None; }
            out[n] = (cs, ce - cs); n += 1; cs = ns; ce = ne;
        }
    }
    if have {
        if n >= out.len() { return None; }
        out[n] = (cs, ce - cs); n += 1;
    }
    Some(n)
}

fn orig_disjoint_images(prev: &[u64], next: &[u64]) -> bool {
    for &b in next {
        if prev.contains(&b) { return false; }
    }
    true
}

#[inline(never)]
fn orig_lower_one(src: u64, dst: u64, sa_in: u64, da_in: u64, exact_gfx: bool) -> (u64, u64, u64) {
    ref_lower(src, dst, sa_in, da_in, exact_gfx).unwrap_or((bv2::DEP_NONE, 0, 0))
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn matched_lower_batch(ss: &[u64], ds: &[u64], sa: &[u64], da: &[u64], exact_gfx: bool, op: &mut [u64], ov: &mut [u64], om: &mut [u64]) {
    let bm = |nz: u64, mask: u64| -> u64 { let b = (nz | nz.wrapping_neg()) >> 63; b.wrapping_neg() & mask };
    let exp_s = |s: u64| -> u64 {
        if s & !EVERYTHING != 0 { return u64::MAX; }
        s | bm(s & PS_ALL_COMMANDS, EVERYTHING)
            | bm(s & PS_ALL_GRAPHICS, GRAPHICS_ALL)
            | bm(s & PS_VERTEX_INPUT, PS_INDEX_INPUT | PS_VERTEX_ATTR_INPUT)
            | bm(s & PS_PRE_RAST, PRE_RAST_EXP)
            | bm(s & PS_ALL_TRANSFER, TRANSFER_ALL)
    };
    let exp_a = |a: u64| -> u64 {
        if a & !MODELLED_ACCESS != 0 { return u64::MAX; }
        a | bm(a & AC_MEMORY_READ, READS_MODEL)
            | bm(a & AC_MEMORY_WRITE, WRITES_MODEL)
            | bm(a & AC_SHADER_READ, AC_SHADER_SAMPLED_READ | AC_SHADER_STORAGE_READ)
            | bm(a & AC_SHADER_WRITE, AC_SHADER_STORAGE_WRITE)
    };
    let col_ft = |e: u64| -> (u16, u16) {
        let mask_gfx = exact_gfx && (e & GFX_EXT_BITS == 0 || e & GFX_EXT_BITS == GFX_EXT_BITS) && (e & RT_AS_BITS == 0 || e & RT_AS_BITS == RT_AS_BITS);
        let te = if mask_gfx { e & !GFX_EXT_BITS } else { e };
        let pre_m = PS_TESS_CONTROL | PS_TESS_EVAL | PS_GEOMETRY_SHADER | PS_TASK_SHADER | PS_MESH_SHADER;
        let xfer_m = PS_COPY | PS_RESOLVE | PS_BLIT | PS_CLEAR;
        let oth_m = GFX_EXT_BITS | RT_AS_BITS;
        let full = bm(e & PS_DRAW_INDIRECT, 1 << 0) | bm(e & PS_INDEX_INPUT, 1 << 1) | bm(e & PS_VERTEX_ATTR_INPUT, 1 << 2)
            | bm(e & PS_VERTEX_SHADER, 1 << 3) | bm(e & PS_EARLY_FRAG_TESTS, 1 << 4) | bm(e & PS_FRAGMENT_SHADER, 1 << 5)
            | bm(e & PS_LATE_FRAG_TESTS, 1 << 6) | bm(e & PS_COLOR_OUT, 1 << 7) | bm(e & PS_COMPUTE_SHADER, 1 << 8)
            | if e & pre_m == pre_m { 1 << 9 } else { 0 } | if e & xfer_m == xfer_m { 1 << 10 } else { 0 } | if e & oth_m == oth_m { 1 << 11 } else { 0 };
        let touched = bm(te & PS_DRAW_INDIRECT, 1 << 0) | bm(te & PS_INDEX_INPUT, 1 << 1) | bm(te & PS_VERTEX_ATTR_INPUT, 1 << 2)
            | bm(te & PS_VERTEX_SHADER, 1 << 3) | bm(te & PS_EARLY_FRAG_TESTS, 1 << 4) | bm(te & PS_FRAGMENT_SHADER, 1 << 5)
            | bm(te & PS_LATE_FRAG_TESTS, 1 << 6) | bm(te & PS_COLOR_OUT, 1 << 7) | bm(te & PS_COMPUTE_SHADER, 1 << 8)
            | bm(te & pre_m, 1 << 9) | bm(te & xfer_m, 1 << 10) | bm(te & oth_m, 1 << 11);
        (full as u16, touched as u16)
    };
    for i in 0..ss.len() {
        let (es, ed, ea, eb) = (exp_s(ss[i]), exp_s(ds[i]), exp_a(sa[i]), exp_a(da[i]));
        if es == u64::MAX || ed == u64::MAX || ea == u64::MAX || eb == u64::MAX {
            op[i] = bv2::DEP_NONE; ov[i] = 0; om[i] = 0; continue;
        }
        let ((s, st), (d, dt)) = (col_ft(es), col_ft(ed));
        let mut writes = 0u64;
        writes |= bm(ea & AC_SHADER_STORAGE_WRITE, (s & ((1 << 3) | (1 << 9) | (1 << 5) | (1 << 8) | (1 << 11))) as u64);
        writes |= bm(ea & AC_COLOR_WRITE, (s & (1 << 7)) as u64);
        writes |= bm(ea & AC_DS_WRITE, (s & ((1 << 4) | (1 << 6))) as u64);
        writes |= bm(ea & AC_TRANSFER_WRITE, (s & (1 << 10)) as u64);
        writes |= bm(ea & AC_AS_WRITE, bm((s & (1 << 11)) as u64, 1 << 12));
        let sh4 = bm(eb & AC_UNIFORM_READ, 1) | bm(eb & AC_SHADER_SAMPLED_READ, 2) | bm(eb & AC_SHADER_STORAGE_READ, 4) | bm(eb & AC_SHADER_STORAGE_WRITE, 8);
        let ds2 = bm(eb & AC_DS_READ, 1) | bm(eb & AC_DS_WRITE, 2);
        let vis = (bm((d & (1 << 3)) as u64, sh4 | bm(eb & AC_AS_READ, 1 << 28))
            | bm((d & (1 << 9)) as u64, sh4 << 4)
            | bm((d & (1 << 5)) as u64, (sh4 << 8) | bm(eb & AC_INPUT_ATTACH_READ, 1 << 27) | bm(eb & AC_AS_READ, 1 << 29))
            | bm((d & (1 << 8)) as u64, (sh4 << 12) | bm(eb & AC_AS_READ, 1 << 30))
            | bm((d & (1 << 0)) as u64, bm(eb & AC_INDIRECT_CMD_READ, 1 << 16))
            | bm((d & (1 << 1)) as u64, bm(eb & AC_INDEX_READ, 1 << 17))
            | bm((d & (1 << 2)) as u64, bm(eb & AC_VERTEX_ATTR_READ, 1 << 18))
            | bm((d & (1 << 4)) as u64, ds2 << 19)
            | bm((d & (1 << 6)) as u64, ds2 << 21)
            | bm((d & (1 << 7)) as u64, bm(eb & AC_COLOR_READ, 1 << 23) | bm(eb & AC_COLOR_WRITE, 1 << 24))
            | bm((d & (1 << 10)) as u64, bm(eb & AC_TRANSFER_READ, 1 << 25) | bm(eb & AC_TRANSFER_WRITE, 1 << 26))
            | bm((d & (1 << 11)) as u64, (sh4 << 31) | bm(eb & AC_AS_READ, 1 << 35) | bm(eb & AC_AS_WRITE, 1 << 36) | bm(eb & AC_COND_READ, 1 << 37) | bm(eb & AC_INDIRECT_CMD_READ, 1 << 38))) << 24;
        let fuzzy = ref_later_cols(if s == st { dt & !d } else { dt });
        op[i] = bv2::pack_global_dep(ref_earlier_cols(s), ref_later_cols(d), writes as u16, s == st && d == dt);
        ov[i] = vis;
        om[i] = (s as u64) | ((d as u64) << 16) | ((fuzzy as u64) << 32);
    }
}

fn bench_ns(iters: u32, mut f: impl FnMut()) -> f64 {
    for _ in 0..(iters / 10).max(5) { f(); }
    let t0 = std::time::Instant::now();
    for _ in 0..iters { f(); }
    t0.elapsed().as_nanos() as f64 / iters as f64
}

#[test]
#[ignore]
fn bench_3way_core0() {
    use std::hint::black_box;
    let mut rng = Rng(0x2026_1229_0714_cafe);
    println!("kernel                       orig_ns  match_ns  blood_ns   vs_orig  vs_match");

    // 1. later_back_images
    for &(n_ev, iters) in &[(16usize, 40_000u32), (48, 15_000)] {
        let mut events = Vec::new();
        let mut deps = Vec::new();
        for ci in 0..n_ev {
            if ci % 2 == 0 {
                events.push((u8::from(ci % 6 == 0), rng.next() & 0xfff));
            } else {
                let first = deps.len() as u32;
                let cnt = 1 + (ci % 2);
                for _ in 0..cnt {
                    match rng.next() % 5 {
                        0..=2 => deps.push(RefDep::Global { se: (rng.next() & 0xfff) as u16, de: (rng.next() & 0xfff) as u16, wr: (rng.next() & 0x1fff) as u16, vis: (rng.next() & 0x007f_ffff_ffff) << 24, exact: true }),
                        3 => deps.push(RefDep::Image((rng.next() & 0x3ff) as u16)),
                        _ => deps.push(RefDep::Opaque),
                    }
                }
                events.push((2, (ci as u64) | ((first as u64) << 32)));
            }
        }
        let ek: Vec<u8> = events.iter().map(|e| e.0).collect();
        let ea: Vec<u64> = events.iter().map(|e| e.1).collect();
        let dp: Vec<u64> = deps.iter().map(|d| match *d { RefDep::Global { se, de, wr, exact, .. } => bv2::pack_global_dep(se, de, wr, exact), RefDep::Image(se) => bv2::pack_image_dep(se), RefDep::Opaque => bv2::DEP_NONE }).collect();
        let dv: Vec<u64> = deps.iter().map(|d| match *d { RefDep::Global { vis, .. } => vis, _ => 0 }).collect();
        let (mut oc, mut of_, mut ocol) = (vec![0u32; events.len()], vec![0u32; events.len()], vec![0u16; deps.len()]);
        let orig = bench_ns(iters, || { black_box(ref_later_back_images(black_box(&events), black_box(&deps))); });
        let blood = bench_ns(iters, || { black_box(bv2::later_back_images(black_box(&ek), black_box(&ea), ek.len(), black_box(&dp), black_box(&dv), dp.len(), &mut oc, &mut of_, &mut ocol)); });
        println!("{:<28} {:7.1}  {:8.1}  {:8.1}  {:7.2}x  {:7.2}x", format!("later_back_images_ev{n_ev}"), orig, orig, blood, orig / blood, orig / blood);
    }

    // 2. lower_batch
    for &(n, iters) in &[(8usize, 60_000u32), (32, 20_000), (128, 6_000)] {
        let stages = [PS_COMPUTE_SHADER, PS_FRAGMENT_SHADER, PS_COLOR_OUT, PS_ALL_GRAPHICS, PS_ALL_TRANSFER, PS_ALL_COMMANDS, PS_VERTEX_SHADER | PS_FRAGMENT_SHADER];
        let accs = [AC_SHADER_READ, AC_SHADER_WRITE, AC_SHADER_STORAGE_WRITE, AC_COLOR_WRITE, AC_MEMORY_READ | AC_MEMORY_WRITE, AC_TRANSFER_WRITE];
        let ss: Vec<u64> = (0..n).map(|_| stages[(rng.next() as usize) % stages.len()]).collect();
        let ds: Vec<u64> = (0..n).map(|_| stages[(rng.next() as usize) % stages.len()]).collect();
        let sa: Vec<u64> = (0..n).map(|_| accs[(rng.next() as usize) % accs.len()]).collect();
        let da: Vec<u64> = (0..n).map(|_| accs[(rng.next() as usize) % accs.len()]).collect();
        let (mut op, mut ov, mut om) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
        let orig = bench_ns(iters, || { for i in 0..n { (op[i], ov[i], om[i]) = orig_lower_one(ss[i], ds[i], sa[i], da[i], true); } black_box(&op); });
        let matched = bench_ns(iters, || { matched_lower_batch(&ss, &ds, &sa, &da, true, &mut op, &mut ov, &mut om); black_box(&op); });
        let blood = bench_ns(iters, || { black_box(bv2::lower_batch(&ss, &ds, &sa, &da, true, &mut op, &mut ov, &mut om)); });
        println!("{:<28} {:7.1}  {:8.1}  {:8.1}  {:7.2}x  {:7.2}x", format!("lower_batch_n{n}"), orig, matched, blood, orig / blood, matched / blood);
    }

    // 3. ranges_intersect_aos (disjoint)
    for &(n, iters) in &[(16usize, 80_000u32), (64, 40_000), (256, 10_000)] {
        let a: Vec<(u64, u64)> = (0..n).map(|i| ((i as u64) * 100, 10)).collect();
        let b: Vec<(u64, u64)> = (0..n).map(|i| ((i as u64) * 100 + 50, 10)).collect();
        let orig = bench_ns(iters, || { black_box(orig_intersect_aos(black_box(&a), black_box(&b))); });
        let matched = bench_ns(iters, || { black_box(matched_intersect_aos(black_box(&a), black_box(&b))); });
        let blood = bench_ns(iters, || { black_box(bv2::ranges_intersect_aos(black_box(&a), black_box(&b))); });
        println!("{:<28} {:7.1}  {:8.1}  {:8.1}  {:7.2}x  {:7.2}x", format!("ranges_intersect_aos_n{n}"), orig, matched, blood, orig / blood, matched / blood);
    }

    // 4. ranges_cover_aos & ranges_merge_aos
    for &(n, iters) in &[(16usize, 80_000u32), (64, 30_000)] {
        let sup: Vec<(u64, u64)> = (0..n).map(|i| ((i as u64) * 100, 80)).collect();
        let sub: Vec<(u64, u64)> = (0..n).map(|i| ((i as u64) * 100 + 10, 20)).collect();
        let orig = bench_ns(iters, || { black_box(matched_cover_aos(black_box(&sup), black_box(&sub))); });
        let blood = bench_ns(iters, || { black_box(bv2::ranges_cover_aos(black_box(&sup), black_box(&sub))); });
        println!("{:<28} {:7.1}  {:8.1}  {:8.1}  {:7.2}x  {:7.2}x", format!("ranges_cover_aos_n{n}"), orig, orig, blood, orig / blood, orig / blood);

        let b: Vec<(u64, u64)> = (0..n).map(|i| ((i as u64) * 100 + 50, 60)).collect();
        let mut out = vec![(0u64, 0u64); n * 2 + 1];
        let orig_m = bench_ns(iters, || { black_box(matched_merge_aos(black_box(&sup), black_box(&b), &mut out)); });
        let blood_m = bench_ns(iters, || { black_box(bv2::ranges_merge_aos(black_box(&sup), black_box(&b), &mut out)); });
        println!("{:<28} {:7.1}  {:8.1}  {:8.1}  {:7.2}x  {:7.2}x", format!("ranges_merge_aos_n{n}"), orig_m, orig_m, blood_m, orig_m / blood_m, orig_m / blood_m);
    }

    // 5. barriers_disjoint_images
    for &(n, iters) in &[(4usize, 100_000u32), (8, 80_000), (16, 40_000), (32, 15_000), (64, 5_000)] {
        let prev: Vec<u64> = (0..n).map(|i| 1000 + i as u64).collect();
        let next: Vec<u64> = (0..n).map(|i| 5000 + i as u64).collect();
        let orig = bench_ns(iters, || { black_box(orig_disjoint_images(black_box(&prev), black_box(&next))); });
        let blood = bench_ns(iters, || { black_box(bv2::barriers_disjoint_images(black_box(&prev), black_box(&next))); });
        println!("{:<28} {:7.1}  {:8.1}  {:8.1}  {:7.2}x  {:7.2}x", format!("disjoint_images_n{n}"), orig, orig, blood, orig / blood, orig / blood);
    }

    // 6. dedup_images_mixed (bv2 vs Rust vs vr2)
    for &(n, iters) in &[(16usize, 40_000u32), (32, 15_000), (64, 5_000)] {
        let img: Vec<u64> = (0..n).map(|i| 100 + (i as u64 % 8)).collect();
        let k0 = vec![1u64; n]; let k1 = vec![1u64; n]; let k2 = vec![1u64; n];
        let lqf: Vec<u64> = (0..n).map(|i| (i % 3) as u64).collect();
        let ss = vec![PS_COMPUTE_SHADER; n];
        let ds = vec![PS_FRAGMENT_SHADER; n];
        let sa0 = vec![AC_SHADER_WRITE; n];
        let da0 = vec![AC_SHADER_READ; n];
        let plain = vec![1u8; n];
        let (mut sa, mut da) = (sa0.clone(), da0.clone());
        let orig = bench_ns(iters, || { sa.copy_from_slice(&sa0); da.copy_from_slice(&da0); black_box(ref_dedup_mixed(&img, &k0, &k1, &k2, &lqf, &ss, &ds, &mut sa, &mut da, &plain)); });
        let vr2 = bench_ns(iters, || { sa.copy_from_slice(&sa0); da.copy_from_slice(&da0); black_box(victory_blood::vk_replay_v2::dedup_images_mixed(&img, &k0, &k1, &k2, &lqf, &ss, &ds, &mut sa, &mut da, &plain, n)); });
        let blood = bench_ns(iters, || { sa.copy_from_slice(&sa0); da.copy_from_slice(&da0); black_box(bv2::dedup_images_mixed(&img, &k0, &k1, &k2, &lqf, &ss, &ds, &mut sa, &mut da, &plain, n)); });
        println!("{:<28} {:7.1}  {:8.1}  {:8.1}  {:7.2}x  {:7.2}x (vr2={vr2:.1})", format!("dedup_mixed_n{n}"), orig, orig, blood, orig / blood, vr2 / blood);
    }
}
