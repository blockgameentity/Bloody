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


mod bench;
