//! Pure-Rust reference implementations for the 3-way `cmd_replay` benchmark:
//! Live Rust (mirroring `victory-vulkan::title_barrier::{ledger, later}`) and
//! Matched-algorithm safe Rust (same SoA, `open_mask`, and 12-mask `pairs_cols`).

use victory_blood::cmd_replay as blood;

pub const COLS: usize = 12;
pub const ALL_COLS: u16 = 0xfff;
pub const PIPE: u16 = 0xff;
pub const CS: u16 = 1 << 8;
pub const PRE: u16 = 1 << 9;
pub const XFER: u16 = 1 << 10;
pub const OTHER: u16 = 1 << 11;
pub const IND: u16 = 1 << 0;
pub const AS_WRITER: u8 = 12;
pub const VIRTUAL: u8 = 13;
pub const AVAIL: u32 = 12;
pub const VIS: u32 = 24;
pub const EXEC_MASK: u64 = ALL_COLS as u64;
pub const AVAIL_MASK: u64 = (ALL_COLS as u64) << AVAIL;
const MAX_EPOCHS: usize = 4;

const PAIRS_COL: [u16; 39] = [
    1 << 3, 1 << 3, 1 << 3, 1 << 3,
    1 << 9, 1 << 9, 1 << 9, 1 << 9,
    1 << 5, 1 << 5, 1 << 5, 1 << 5,
    1 << 8, 1 << 8, 1 << 8, 1 << 8,
    1 << 0, 1 << 1, 1 << 2,
    1 << 4, 1 << 4,
    1 << 6, 1 << 6,
    1 << 7, 1 << 7,
    1 << 10, 1 << 10,
    1 << 5, 1 << 3, 1 << 5, 1 << 8,
    1 << 11, 1 << 11, 1 << 11, 1 << 11, 1 << 11, 1 << 11, 1 << 11, 1 << 11,
];

const PAIRS_OF: [u64; COLS] = {
    let mut out = [0u64; COLS];
    let mut i = 0;
    while i < 39 {
        out[PAIRS_COL[i].trailing_zeros() as usize] |= 1u64 << (i as u32 + VIS);
        i += 1;
    }
    out
};

#[inline]
pub const fn earlier(c: u16) -> u16 {
    let pipe = c & PIPE;
    let mut out = c;
    if pipe != 0 {
        out |= (1u16 << (16 - pipe.leading_zeros())) - 1;
    }
    if c & CS != 0 {
        out |= IND;
    }
    out
}

#[inline]
pub const fn later(c: u16) -> u16 {
    let pipe = c & PIPE;
    let mut out = c;
    if pipe != 0 {
        out |= PIPE & !((1u16 << pipe.trailing_zeros()) - 1);
    }
    if c & IND != 0 {
        out |= CS;
    }
    out
}

#[derive(Clone, Copy)]
pub struct Epoch {
    pub producer: u8,
    pub state: u64,
}

impl Epoch {
    #[inline]
    pub const fn col(self) -> u16 {
        match self.producer {
            VIRTUAL.. => 0,
            AS_WRITER => OTHER,
            p => 1 << p,
        }
    }
    #[inline]
    const fn hits(self, d: &Dep) -> (bool, bool) {
        let exec = d.src_exec as u64 & (self.col() as u64 | self.state) != 0;
        let direct = self.producer < VIRTUAL && d.writes & (1 << self.producer) != 0;
        (exec, direct || d.src_exec as u64 & (self.state >> AVAIL) != 0)
    }
    #[inline]
    const fn global(self, d: &Dep) -> u64 {
        let (exec, avail) = self.hits(d);
        let mut out = 0;
        if exec {
            out |= d.dst_exec as u64;
        }
        if avail {
            out |= (d.dst_exec as u64) << AVAIL | d.vis;
        }
        out
    }
}

#[derive(Clone, Copy)]
pub struct Dep {
    pub src: u16,
    pub dst: u16,
    pub src_exec: u16,
    pub dst_exec: u16,
    pub writes: u16,
    pub vis: u64,
    pub exact: bool,
}

pub fn live_flush_single_dedup(epochs: &mut [Epoch], len: &mut usize, d: &Dep) {
    let mut changed = false;
    for e in &mut epochs[..*len] {
        let add = e.global(d);
        changed |= add & !e.state != 0;
        e.state |= add;
    }
    if changed {
        let mut seen = [[0u64; MAX_EPOCHS]; AS_WRITER as usize + 1];
        let mut lens = [0u8; AS_WRITER as usize + 1];
        let mut w = 0usize;
        for i in 0..*len {
            let e = epochs[i];
            let p = e.producer as usize;
            let mut keep = true;
            if p < lens.len() {
                let n = lens[p] as usize;
                let s = &mut seen[p];
                if s[..n].contains(&e.state) {
                    keep = false;
                } else if n < MAX_EPOCHS {
                    s[n] = e.state;
                    lens[p] += 1;
                }
            }
            if keep {
                epochs[w] = e;
                w += 1;
            }
        }
        *len = w;
    }
}

pub fn live_work_in(epochs: &[Epoch], cols: u16) -> (u16, u16) {
    let mut has_zero = 0u16;
    let mut counts = [0u8; AS_WRITER as usize + 1];
    for e in epochs {
        if e.producer <= AS_WRITER {
            counts[e.producer as usize] += 1;
            if e.state == 0 {
                has_zero |= 1u16 << e.producer;
            }
        }
    }
    let (mut push, mut merge) = (0u16, 0u16);
    for p in 0..=AS_WRITER {
        let col = if p == AS_WRITER { OTHER } else { 1 << p };
        if col & cols != 0 && has_zero & (1u16 << p) == 0 {
            push |= 1 << p;
            if counts[p as usize] as usize >= MAX_EPOCHS {
                merge |= 1 << p;
            }
        }
    }
    (push, merge)
}

pub fn live_judge_nobatch(epochs: &[Epoch], d: &Dep, wanted: u64) -> blood::JudgeVerdict {
    let mut open = [(Epoch { producer: 0, state: 0 }, 0u64); 64];
    let mut open_len = 0usize;
    let (mut src, mut need) = (0u16, 0u64);
    for &e in epochs {
        let miss = (e.global(d) & !e.state) & wanted;
        if miss == 0 {
            continue;
        }
        need |= miss;
        let direct = if miss & !EXEC_MASK != 0 {
            e.producer <= AS_WRITER && d.writes & (1 << e.producer) != 0
        } else {
            d.src & e.col() != 0
        };
        if direct {
            src |= e.col() & d.src;
        }
        open[open_len] = (e, miss);
        open_len += 1;
    }
    if open_len == 0 {
        return blood::JudgeVerdict::Drop;
    }
    for &(e, miss) in &open[..open_len] {
        let ok = |n: u16| {
            let part = Dep {
                src_exec: earlier(n),
                writes: d.writes & (n | u16::from(n & OTHER != 0) << AS_WRITER),
                ..*d
            };
            miss & !e.global(&part) == 0
        };
        if ok(src) {
            continue;
        }
        let class = [CS, XFER, PIPE | PRE, OTHER]
            .into_iter()
            .filter(|c| src & c != 0)
            .fold(0, |a, c| a | c);
        let fits = |c: &u16| d.src & c != 0 && ok(src | c);
        let all = (0..COLS as u32).map(|i| 1u16 << i);
        let pick = all.clone().filter(|c| c & class != 0).find(fits)
            .or_else(|| all.filter(|c| c & class == 0).find(fits));
        match pick {
            Some(c) => src |= c,
            None => return blood::JudgeVerdict::Keep,
        }
    }
    let (need_exec, mut dst) = (((need & EXEC_MASK) | (need & AVAIL_MASK) >> AVAIL) as u16, 0u16);
    for (i, &c) in PAIRS_COL.iter().enumerate() {
        if need & (1u64 << (i as u32 + VIS)) != 0 {
            dst |= c & d.dst;
        }
    }
    dst |= need_exec & d.dst;
    for i in 0..COLS {
        let c = 1u16 << i;
        if need_exec & c != 0 && later(dst) & c == 0 {
            dst |= (0..COLS).map(|k| 1u16 << k).find(|k| d.dst & k != 0 && later(*k) & c != 0).unwrap_or(0);
        }
    }
    if src == d.src && dst == d.dst {
        blood::JudgeVerdict::Keep
    } else {
        blood::JudgeVerdict::Narrow { src, dst }
    }
}

pub fn live_later_back(
    ev_kind: &[u8],
    ev_arg: &[u64],
    deps: &[Option<Dep>],
    out_at_cmd: &mut [u32],
    out_at_first: &mut [u32],
    out_cols: &mut [u16],
) -> usize {
    out_cols[..deps.len()].fill(0);
    let mut cov_src = [0u16; COLS];
    let mut cov_wr = [0u16; COLS];
    let mut cov_vis = [0u64; COLS];
    let mut live = 0u16;
    let (mut at, mut end, mut at_cnt) = (ev_kind.len(), deps.len(), 0usize);
    while at > 0 {
        if ev_kind[at - 1] != 2 {
            live &= !(ev_arg[at - 1] as u16);
            at -= 1;
            continue;
        }
        let from = ev_kind[..at].iter().rposition(|&k| k == 1).map_or(0, |i| i + 1);
        let (group_end, mut outer) = (end, live);
        for p in (from..at).rev() {
            if ev_kind[p] != 2 {
                outer &= !(ev_arg[p] as u16);
            } else {
                let cmd = ev_arg[p] as u32;
                let first = (ev_arg[p] >> 32) as usize;
                out_at_cmd[at_cnt] = cmd;
                out_at_first[at_cnt] = first as u32;
                at_cnt += 1;
                for di in first..end {
                    let Some(d) = deps[di].filter(|d| d.exact) else { continue };
                    let mut m = outer & d.dst_exec;
                    let mut acc = 0u16;
                    while m != 0 {
                        let c = m.trailing_zeros() as usize;
                        m &= m - 1;
                        if d.src_exec & !cov_src[c] == 0
                            && d.writes & !cov_wr[c] == 0
                            && d.vis & PAIRS_OF[c] & !cov_vis[c] == 0
                        {
                            acc |= 1 << c;
                        }
                    }
                    out_cols[di] = acc;
                }
                end = first;
            }
        }
        let mut upto = group_end;
        for p in (from..at).rev() {
            if ev_kind[p] != 2 {
                live &= !(ev_arg[p] as u16);
            } else {
                let first = (ev_arg[p] >> 32) as usize;
                for &opt_d in &deps[first..upto] {
                    let Some(d) = opt_d else { continue };
                    let mut m = d.dst_exec;
                    while m != 0 {
                        let c = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let holds = d.src_exec & !cov_src[c] == 0
                            && d.writes & !cov_wr[c] == 0
                            && d.vis & PAIRS_OF[c] & !cov_vis[c] == 0;
                        if live & (1 << c) == 0 || !holds {
                            cov_src[c] = d.src_exec;
                            cov_wr[c] = d.writes;
                            cov_vis[c] = d.vis;
                        }
                    }
                    live |= d.dst_exec;
                }
                upto = first;
            }
        }
        if deps[end..group_end].iter().any(|d| !d.is_some_and(|d| d.exact)) {
            live = 0;
        }
        for d in deps[end..group_end].iter().flatten() {
            let mut m = live & d.src_exec;
            while m != 0 {
                let c = m.trailing_zeros() as usize;
                m &= m - 1;
                cov_src[c] &= d.src_exec;
                cov_wr[c] &= d.writes;
            }
        }
        at = from;
    }
    out_at_cmd[..at_cnt].reverse();
    out_at_first[..at_cnt].reverse();
    at_cnt
}

#[inline]
fn bit_mask(nz: u64, mask: u64) -> u64 {
    if nz != 0 { mask } else { 0 }
}

#[inline]
fn matched_global(st: u64, meta: u64, se: u64, de: u64, wr: u64, av: u64) -> u64 {
    let col = meta & 0xfff;
    let dbit = (meta >> 16) & 0x1fff;
    bit_mask(se & (col | st), de) | bit_mask((wr & dbit) | (se & (st >> 12)), av)
}

#[inline]
fn matched_pairs_cols(nv: u64) -> u64 {
    bit_mask(nv & 0x0000_0001_0000, 1 << 0)
        | bit_mask(nv & 0x0000_0002_0000, 1 << 1)
        | bit_mask(nv & 0x0000_0004_0000, 1 << 2)
        | bit_mask(nv & 0x0000_1000_000f, 1 << 3)
        | bit_mask(nv & 0x0000_0018_0000, 1 << 4)
        | bit_mask(nv & 0x0000_2800_0f00, 1 << 5)
        | bit_mask(nv & 0x0000_0060_0000, 1 << 6)
        | bit_mask(nv & 0x0000_0180_0000, 1 << 7)
        | bit_mask(nv & 0x0000_4000_f000, 1 << 8)
        | bit_mask(nv & 0x0000_0000_00f0, 1 << 9)
        | bit_mask(nv & 0x0000_0600_0000, 1 << 10)
        | bit_mask(nv & 0x007f_8000_0000, 1 << 11)
}

pub fn matched_flush_single_dedup(soa: &mut [u64; 128], n: usize, d_packed: u64, d_vis: u64) -> usize {
    let se = d_packed & 0xffff;
    let de = (d_packed >> 16) & 0xffff;
    let wr = (d_packed >> 32) & 0xffff;
    let av = (de << AVAIL) | d_vis;
    let mut changed = 0u64;
    for i in 0..n {
        let st = soa[i];
        let add = matched_global(st, soa[64 + i], se, de, wr, av);
        changed |= add & !st;
        soa[i] = st | add;
    }
    if changed == 0 {
        return n;
    }
    let mut seen = [0u64; 52];
    let mut lens = [0u8; 13];
    let mut w = 0usize;
    for i in 0..n {
        let st = soa[i];
        let meta = soa[64 + i];
        let p = ((meta >> 32) & 0xff) as usize;
        let mut keep = true;
        if p <= 12 {
            let cnt = lens[p] as usize;
            let base = p * 4;
            if seen[base..base + cnt].contains(&st) {
                keep = false;
            } else if cnt < 4 {
                seen[base + cnt] = st;
                lens[p] = (cnt + 1) as u8;
            }
        }
        if keep {
            soa[w] = st;
            soa[64 + w] = meta;
            w += 1;
        }
    }
    w
}

pub fn matched_judge_nobatch(soa: &[u64; 128], n: usize, d_packed: u64, d_vis_dst: u64, wanted: u64) -> blood::JudgeVerdict {
    let se = d_packed & 0xffff;
    let de = (d_packed >> 16) & 0xffff;
    let wr = (d_packed >> 32) & 0xffff;
    let d_src = (d_packed >> 48) & 0xffff;
    let d_dst = d_vis_dst & 0xfff;
    let av = (de << AVAIL) | (d_vis_dst & !0xff_ffff);
    let (mut open_mask, mut src, mut need) = (0u64, 0u64, 0u64);
    for i in 0..n {
        let st = soa[i];
        let meta = soa[64 + i];
        let miss = (matched_global(st, meta, se, de, wr, av) & !st) & wanted;
        if miss != 0 {
            open_mask |= 1u64 << i;
            need |= miss;
            let ecol = meta & 0xfff;
            let edbit = (meta >> 16) & 0x1fff;
            let direct = if miss & !EXEC_MASK != 0 { wr & edbit != 0 } else { d_src & ecol != 0 };
            if direct {
                src |= ecol & d_src;
            }
        }
    }
    if open_mask == 0 {
        return blood::JudgeVerdict::Drop;
    }
    let mut m = open_mask;
    while m != 0 {
        let idx = m.trailing_zeros() as usize;
        m &= m - 1;
        let st = soa[idx];
        let meta = soa[64 + idx];
        let miss = (matched_global(st, meta, se, de, wr, av) & !st) & wanted;
        let ok = |s: u64| {
            let add = matched_global(st, meta, earlier(s as u16) as u64, de, wr & (s | bit_mask(s & OTHER as u64, 1 << 12)), av);
            miss & !add == 0
        };
        if !ok(src) {
            let cls = bit_mask(src & CS as u64, CS as u64)
                | bit_mask(src & XFER as u64, XFER as u64)
                | bit_mask(src & (PIPE | PRE) as u64, (PIPE | PRE) as u64)
                | bit_mask(src & OTHER as u64, OTHER as u64);
            let mut picked = 0u64;
            for c in 0..COLS {
                let bit = 1u64 << c;
                if d_src & bit != 0 && bit & cls != 0 && ok(src | bit) {
                    picked = bit;
                    break;
                }
            }
            if picked == 0 {
                for c in 0..COLS {
                    let bit = 1u64 << c;
                    if d_src & bit != 0 && bit & cls == 0 && ok(src | bit) {
                        picked = bit;
                        break;
                    }
                }
            }
            if picked == 0 {
                return blood::JudgeVerdict::Keep;
            }
            src |= picked;
        }
    }
    let need_exec = (need & EXEC_MASK) | ((need & AVAIL_MASK) >> AVAIL);
    let mut dst = (matched_pairs_cols(need >> VIS) & d_dst) | (need_exec & d_dst);
    let left = need_exec & !(later(dst as u16) as u64);
    if left != 0 {
        for i in 0..COLS {
            let c = 1u64 << i;
            if left & c != 0 {
                for k in 0..COLS {
                    let kc = 1u64 << k;
                    if d_dst & kc != 0 && (later(kc as u16) as u64) & c != 0 {
                        dst |= kc;
                        break;
                    }
                }
            }
        }
    }
    if src == d_src && dst == d_dst {
        blood::JudgeVerdict::Keep
    } else {
        blood::JudgeVerdict::Narrow { src: src as u16, dst: dst as u16 }
    }
}

pub fn matched_work_in(soa: &[u64; 128], n: usize, cols: u16) -> (u16, u16) {
    let mut has_zero = 0u16;
    let mut counts = [0u8; 13];
    for i in 0..n {
        let p = ((soa[64 + i] >> 32) & 0xff) as usize;
        if p <= 12 {
            counts[p] += 1;
            if soa[i] == 0 {
                has_zero |= 1 << p;
            }
        }
    }
    let (mut push, mut merge) = (0u16, 0u16);
    for (p, &cnt) in counts.iter().enumerate() {
        let col = if p == 12 { OTHER } else { 1 << p };
        if col & cols != 0 && has_zero & (1 << p) == 0 {
            push |= 1 << p;
            if cnt >= 4 {
                merge |= 1 << p;
            }
        }
    }
    (push, merge)
}
