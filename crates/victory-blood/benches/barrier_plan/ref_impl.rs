//! Verbatim live-Rust reference implementations from `victory-vulkan` for
//! bit-exact parity checks and head-to-head benchmarking.

pub const PS_DRAW_INDIRECT: u64 = 0x2;
pub const PS_VERTEX_INPUT: u64 = 0x4;
pub const PS_VERTEX_SHADER: u64 = 0x8;
pub const PS_TESS_CONTROL: u64 = 0x10;
pub const PS_TESS_EVAL: u64 = 0x20;
pub const PS_GEOMETRY_SHADER: u64 = 0x40;
pub const PS_FRAGMENT_SHADER: u64 = 0x80;
pub const PS_EARLY_FRAG_TESTS: u64 = 0x100;
pub const PS_LATE_FRAG_TESTS: u64 = 0x200;
pub const PS_COLOR_OUT: u64 = 0x400;
pub const PS_COMPUTE_SHADER: u64 = 0x800;
pub const PS_ALL_TRANSFER: u64 = 0x1000;
pub const PS_ALL_GRAPHICS: u64 = 0x8000;
pub const PS_ALL_COMMANDS: u64 = 0x1_0000;
pub const PS_COND_RENDERING: u64 = 0x4_0000;
pub const PS_TASK_SHADER: u64 = 0x8_0000;
pub const PS_MESH_SHADER: u64 = 0x10_0000;
pub const PS_RAY_TRACING: u64 = 0x20_0000;
pub const PS_FSR_ATTACHMENT: u64 = 0x40_0000;
pub const PS_TRANSFORM_FEEDBACK: u64 = 0x100_0000;
pub const PS_AS_BUILD: u64 = 0x200_0000;
pub const PS_AS_COPY: u64 = 0x1000_0000;
pub const PS_COPY: u64 = 0x1_0000_0000;
pub const PS_RESOLVE: u64 = 0x2_0000_0000;
pub const PS_BLIT: u64 = 0x4_0000_0000;
pub const PS_CLEAR: u64 = 0x8_0000_0000;
pub const PS_INDEX_INPUT: u64 = 0x10_0000_0000;
pub const PS_VERTEX_ATTR_INPUT: u64 = 0x20_0000_0000;
pub const PS_PRE_RAST: u64 = 0x40_0000_0000;

pub const GRAPHICS: u64 = PS_DRAW_INDIRECT
    | PS_VERTEX_INPUT
    | PS_INDEX_INPUT
    | PS_VERTEX_ATTR_INPUT
    | PS_VERTEX_SHADER
    | PS_TESS_CONTROL
    | PS_TESS_EVAL
    | PS_GEOMETRY_SHADER
    | PS_PRE_RAST
    | PS_TASK_SHADER
    | PS_MESH_SHADER
    | PS_FRAGMENT_SHADER
    | PS_EARLY_FRAG_TESTS
    | PS_LATE_FRAG_TESTS
    | PS_COLOR_OUT
    | PS_COND_RENDERING
    | PS_TRANSFORM_FEEDBACK
    | PS_FSR_ATTACHMENT
    | PS_ALL_GRAPHICS;

pub const TRANSFER: u64 = PS_ALL_TRANSFER | PS_COPY | PS_RESOLVE | PS_BLIT | PS_CLEAR;
pub const EVERYTHING: u64 =
    GRAPHICS | TRANSFER | PS_COMPUTE_SHADER | PS_AS_BUILD | PS_AS_COPY | PS_RAY_TRACING | PS_ALL_COMMANDS;
pub const SHADER_STAGES: u64 = PS_COMPUTE_SHADER
    | PS_VERTEX_SHADER
    | PS_TESS_CONTROL
    | PS_TESS_EVAL
    | PS_GEOMETRY_SHADER
    | PS_PRE_RAST
    | PS_TASK_SHADER
    | PS_MESH_SHADER
    | PS_FRAGMENT_SHADER
    | PS_ALL_GRAPHICS
    | PS_RAY_TRACING;

pub const AC_INDIRECT_CMD_READ: u64 = 0x1;
pub const AC_INDEX_READ: u64 = 0x2;
pub const AC_VERTEX_ATTR_READ: u64 = 0x4;
pub const AC_UNIFORM_READ: u64 = 0x8;
pub const AC_INPUT_ATTACH_READ: u64 = 0x10;
pub const AC_SHADER_READ: u64 = 0x20;
pub const AC_SHADER_WRITE: u64 = 0x40;
pub const AC_COLOR_READ: u64 = 0x80;
pub const AC_COLOR_WRITE: u64 = 0x100;
pub const AC_DS_READ: u64 = 0x200;
pub const AC_DS_WRITE: u64 = 0x400;
pub const AC_TRANSFER_READ: u64 = 0x800;
pub const AC_TRANSFER_WRITE: u64 = 0x1000;
pub const AC_MEMORY_READ: u64 = 0x8000;
pub const AC_MEMORY_WRITE: u64 = 0x1_0000;
pub const AC_COND_READ: u64 = 0x10_0000;
pub const AC_AS_READ: u64 = 0x20_0000;
pub const AC_AS_WRITE: u64 = 0x40_0000;
pub const AC_SHADER_SAMPLED_READ: u64 = 0x1_0000_0000;
pub const AC_SHADER_STORAGE_READ: u64 = 0x2_0000_0000;
pub const AC_SHADER_STORAGE_WRITE: u64 = 0x4_0000_0000;

pub const READS: u64 = AC_INDIRECT_CMD_READ
    | AC_INDEX_READ
    | AC_VERTEX_ATTR_READ
    | AC_UNIFORM_READ
    | AC_INPUT_ATTACH_READ
    | AC_SHADER_READ
    | AC_SHADER_SAMPLED_READ
    | AC_SHADER_STORAGE_READ
    | AC_COLOR_READ
    | AC_DS_READ
    | AC_TRANSFER_READ
    | AC_COND_READ
    | AC_AS_READ
    | AC_MEMORY_READ;

pub const WRITES: u64 = AC_SHADER_WRITE
    | AC_SHADER_STORAGE_WRITE
    | AC_COLOR_WRITE
    | AC_DS_WRITE
    | AC_TRANSFER_WRITE
    | AC_AS_WRITE
    | AC_MEMORY_WRITE;

pub const ALL_WRITES: u64 = AC_SHADER_WRITE
    | AC_SHADER_STORAGE_WRITE
    | AC_COLOR_WRITE
    | AC_DS_WRITE
    | AC_TRANSFER_WRITE
    | AC_MEMORY_WRITE;

pub const ALL_READS: u64 = AC_SHADER_READ
    | AC_SHADER_SAMPLED_READ
    | AC_SHADER_STORAGE_READ
    | AC_UNIFORM_READ
    | AC_INDIRECT_CMD_READ
    | AC_TRANSFER_READ
    | AC_MEMORY_READ;

const ORDER: [u64; 8] = [
    PS_DRAW_INDIRECT,
    PS_INDEX_INPUT,
    PS_VERTEX_ATTR_INPUT,
    PS_VERTEX_SHADER,
    PS_EARLY_FRAG_TESTS,
    PS_FRAGMENT_SHADER,
    PS_LATE_FRAG_TESTS,
    PS_COLOR_OUT,
];

pub fn expand_stages(stages: u64) -> Option<u64> {
    if stages & !EVERYTHING != 0 {
        return None;
    }
    let mut out = stages;
    if stages & PS_ALL_COMMANDS != 0 {
        out |= EVERYTHING;
    }
    if stages & PS_ALL_GRAPHICS != 0 {
        out |= GRAPHICS;
    }
    if stages & PS_VERTEX_INPUT != 0 {
        out |= PS_INDEX_INPUT | PS_VERTEX_ATTR_INPUT;
    }
    if stages & PS_PRE_RAST != 0 {
        out |= PS_VERTEX_SHADER
            | PS_TESS_CONTROL
            | PS_TESS_EVAL
            | PS_GEOMETRY_SHADER
            | PS_TASK_SHADER
            | PS_MESH_SHADER;
    }
    if stages & PS_ALL_TRANSFER != 0 {
        out |= TRANSFER;
    }
    Some(out)
}

pub fn expand_access(access: u64) -> Option<u64> {
    if access & !(READS | WRITES) != 0 {
        return None;
    }
    let mut out = access;
    if access & AC_MEMORY_READ != 0 {
        out |= READS;
    }
    if access & AC_MEMORY_WRITE != 0 {
        out |= WRITES;
    }
    if access & AC_SHADER_READ != 0 {
        out |= AC_SHADER_SAMPLED_READ | AC_SHADER_STORAGE_READ;
    }
    if access & AC_SHADER_WRITE != 0 {
        out |= AC_SHADER_STORAGE_WRITE;
    }
    Some(out)
}

pub fn logically_earlier(stages: u64) -> u64 {
    let mut out = stages;
    if let Some(last) = ORDER.iter().rposition(|&s| stages & s == s) {
        for &s in &ORDER[..last] {
            out |= s;
        }
    }
    if stages & PS_COMPUTE_SHADER != 0 {
        out |= PS_DRAW_INDIRECT;
    }
    out
}

pub fn logically_later(stages: u64) -> u64 {
    let mut out = stages;
    if let Some(first) = ORDER.iter().position(|&s| stages & s == s) {
        for &s in &ORDER[first..] {
            out |= s;
        }
    }
    if stages & PS_DRAW_INDIRECT != 0 {
        out |= PS_COMPUTE_SHADER;
    }
    out
}

pub fn d3d12_sync_to_stage(sync: u32) -> u64 {
    if sync == 0 {
        return 0;
    }
    const KNOWN: u32 = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x8000;
    if sync & 0x1 != 0 || sync & !KNOWN != 0 {
        return PS_ALL_COMMANDS;
    }
    let mut out = 0u64;
    if sync & 0x2 != 0 { out |= PS_ALL_GRAPHICS; }
    if sync & 0x4 != 0 { out |= PS_INDEX_INPUT; }
    if sync & 0x8 != 0 { out |= PS_VERTEX_ATTR_INPUT | PS_PRE_RAST; }
    if sync & 0x10 != 0 { out |= PS_FRAGMENT_SHADER; }
    if sync & 0x20 != 0 { out |= PS_EARLY_FRAG_TESTS | PS_LATE_FRAG_TESTS; }
    if sync & 0x40 != 0 { out |= PS_COLOR_OUT; }
    if sync & 0x80 != 0 { out |= PS_COMPUTE_SHADER; }
    if sync & (0x200 | 0x400 | 0x8000) != 0 { out |= PS_ALL_TRANSFER | PS_COMPUTE_SHADER; }
    if sync & 0x800 != 0 { out |= PS_DRAW_INDIRECT; }
    if sync & 0x1000 != 0 { out |= PS_VERTEX_ATTR_INPUT | PS_PRE_RAST | PS_FRAGMENT_SHADER | PS_COMPUTE_SHADER; }
    if sync & 0x2000 != 0 { out |= PS_VERTEX_ATTR_INPUT | PS_PRE_RAST | PS_COMPUTE_SHADER; }
    out
}

pub fn d3d12_access_to_vk(access: u32, is_src: bool) -> u64 {
    let generic = if is_src { AC_MEMORY_WRITE } else { AC_MEMORY_READ | AC_MEMORY_WRITE };
    if access == 0x8000_0000 { return 0; }
    if access == 0 { return generic; }
    let mut out = 0u64;
    if access & 0x1 != 0 { out |= AC_VERTEX_ATTR_READ; }
    if access & 0x2 != 0 { out |= AC_UNIFORM_READ; }
    if access & 0x4 != 0 { out |= AC_INDEX_READ; }
    if access & 0x8 != 0 { out |= AC_COLOR_READ | AC_COLOR_WRITE; }
    if access & 0x10 != 0 { out |= AC_SHADER_READ | AC_SHADER_WRITE; }
    if access & 0x20 != 0 { out |= AC_DS_WRITE | AC_DS_READ; }
    if access & 0x40 != 0 { out |= AC_DS_READ; }
    if access & 0x80 != 0 { out |= AC_SHADER_READ; }
    if access & 0x100 != 0 { out |= generic; }
    if access & 0x200 != 0 { out |= AC_INDIRECT_CMD_READ; }
    if access & (0x400 | 0x1000) != 0 { out |= AC_TRANSFER_WRITE; }
    if access & (0x800 | 0x2000) != 0 { out |= AC_TRANSFER_READ; }
    if access & (0x4000 | 0x10000) != 0 { out |= AC_MEMORY_READ; }
    if access & 0x8000 != 0 { out |= AC_MEMORY_WRITE; }
    if out == 0 { return generic; }
    if is_src { out & ALL_WRITES } else { out }
}

pub fn enhanced_live(
    barriers: &[[u32; 4]],
    drop_cross_r2r: bool,
    sync_none: bool,
    exact_indirect: bool,
) -> victory_blood::barrier_plan::EnhancedResult {
    let (mut ss, mut ds, mut sa, mut da) = (0u64, 0u64, 0u64, 0u64);
    let mut dropped_any_r2r = false;
    let (mut half_reads, mut half_src, mut half_dst, mut half_acc) = (0u64, 0u64, 0u64, 0u64);
    let (mut any_whole, mut any_half) = (false, false);
    let mut stats = [0u64; 9];
    for &[sb, sa_raw, ab, aa] in barriers {
        let s_b = d3d12_sync_to_stage(sb);
        let s_a = d3d12_sync_to_stage(sa_raw);
        let read_side = |a: u32| a == 0x8000_0000 || (a != 0 && a & (0x8 | 0x10 | 0x20 | 0x100 | 0x400 | 0x1000 | 0x10000) == 0);
        let is_ask_r2r = read_side(ab) && read_side(aa);
        let concrete_r2r = sb != 0 && sa_raw != 0 && s_b != PS_ALL_COMMANDS && s_a != PS_ALL_COMMANDS
            && ab != 0 && aa != 0 && ab != 0x8000_0000 && aa != 0x8000_0000
            && (ab | aa) & 0x40 == 0
            && d3d12_access_to_vk(ab, true) == 0
            && (d3d12_access_to_vk(aa, false) & ALL_WRITES) == 0;
        let droppable = concrete_r2r && (drop_cross_r2r
            || (matches!((expand_stages(s_b), expand_stages(s_a)), (Some(eb), Some(ea)) if eb & ea == ea)
                && (ab & aa == aa)));
        if droppable {
            dropped_any_r2r = true;
            stats[0] += 1;
            continue;
        }
        if sync_none {
            let half = (sb == 0) != (sa_raw == 0);
            let after = d3d12_access_to_vk(aa, false);
            if half && is_ask_r2r && (ab | aa) & 0x40 == 0 && aa & 0x200 == 0
                && s_b != PS_ALL_COMMANDS && s_a != PS_ALL_COMMANDS
                && d3d12_access_to_vk(ab, true) == 0 && (after & ALL_WRITES) == 0
            {
                half_reads += 1;
                half_src |= s_b;
                half_dst |= s_a;
                if s_a != 0 { half_acc |= after; }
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
        if s_b != 0 { sa |= d3d12_access_to_vk(ab, true); }
        if s_a != 0 { da |= d3d12_access_to_vk(aa, false); }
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
    victory_blood::barrier_plan::EnhancedResult {
        kind, widened_without_bit: widened, indirect_omitted: omitted,
        src_stage: ss, dst_stage: ds, src_access: sa, dst_access: da, stats,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemB {
    pub ss: u64,
    pub ds: u64,
    pub sa: u64,
    pub da: u64,
}

fn strictly_scoped(stages: u64, access: u64) -> Option<u64> {
    if stages & PS_ALL_COMMANDS != 0 || access & (AC_MEMORY_READ | AC_MEMORY_WRITE) != 0 {
        return None;
    }
    let exp = expand_stages(stages)?;
    let _ = expand_access(access)?;
    let mut out = access;
    if exp & PS_DRAW_INDIRECT == 0 { out &= !AC_INDIRECT_CMD_READ; }
    if exp & PS_INDEX_INPUT == 0 { out &= !AC_INDEX_READ; }
    if exp & PS_VERTEX_ATTR_INPUT == 0 { out &= !AC_VERTEX_ATTR_READ; }
    if exp & PS_COLOR_OUT == 0 { out &= !(AC_COLOR_READ | AC_COLOR_WRITE); }
    if exp & (PS_EARLY_FRAG_TESTS | PS_LATE_FRAG_TESTS) == 0 { out &= !(AC_DS_READ | AC_DS_WRITE); }
    if exp & TRANSFER == 0 { out &= !(AC_TRANSFER_READ | AC_TRANSFER_WRITE); }
    if exp & PS_FRAGMENT_SHADER == 0 { out &= !AC_INPUT_ATTACH_READ; }
    if exp & PS_COND_RENDERING == 0 { out &= !AC_COND_READ; }
    if exp & SHADER_STAGES == 0 {
        out &= !(AC_UNIFORM_READ | AC_SHADER_READ | AC_SHADER_SAMPLED_READ | AC_SHADER_STORAGE_READ | AC_SHADER_WRITE | AC_SHADER_STORAGE_WRITE);
    }
    Some(out)
}

pub fn covering_access_pub(a: u64, b: u64) -> Option<u64> {
    covering_access(a, b)
}

pub fn can_merge_other_v2_pub(sa: u64, aa: u64, sb: u64, ab: u64) -> bool {
    can_merge_other_v2(sa, aa, sb, ab)
}

fn covering_access(a: u64, b: u64) -> Option<u64> {
    if a == b { return Some(a); }
    let (Some(ea), Some(eb)) = (expand_access(a), expand_access(b)) else { return None };
    if ea == eb { return Some(a | b); }
    if (ea & eb) == eb && a == AC_SHADER_WRITE && b == AC_SHADER_STORAGE_WRITE { return Some(a); }
    if (eb & ea) == ea && b == AC_SHADER_WRITE && a == AC_SHADER_STORAGE_WRITE { return Some(b); }
    None
}

fn can_merge_other_v2(sa: u64, aa: u64, sb: u64, ab: u64) -> bool {
    if sa & PS_ALL_COMMANDS != 0 || sb & PS_ALL_COMMANDS != 0 { return false; }
    let (Some(ea), Some(eb)) = (expand_stages(sa), expand_stages(sb)) else { return false };
    let shared = ea & eb;
    if shared != 0 {
        if shared != PS_DRAW_INDIRECT { return false; }
        let (Some(sha), Some(shb)) = (strictly_scoped(shared, aa), strictly_scoped(shared, ab)) else { return false };
        if sha != shb || sha != AC_INDIRECT_CMD_READ { return false; }
    }
    let u = aa | ab;
    let ok = |full: u64, only: u64, orig: u64| only == 0 || strictly_scoped(full, u) == Some(orig);
    ok(sa, ea & !eb, aa) && ok(sb, eb & !ea, ab)
}

pub fn reduce_memory_live(mem: &mut Vec<MemB>, tight: bool, tight_v2: bool) -> (usize, usize) {
    mem.retain(|m| {
        let no_s = m.ss == 0 && m.ds == 0;
        let es = m.ss == 0 && m.sa == 0 && m.da == 0;
        let ed = m.ds == 0 && m.sa == 0 && m.da == 0;
        !(no_s || es || ed)
    });
    if mem.len() < 2 { return (0, 0); }
    let mut i = 0;
    while i < mem.len() {
        let mut j = i + 1;
        while j < mem.len() {
            if mem[j].ss == mem[i].ss && mem[j].ds == mem[i].ds {
                mem[i].sa |= mem[j].sa;
                mem[i].da |= mem[j].da;
                mem.remove(j);
            } else { j += 1; }
        }
        i += 1;
    }
    let stage_cov = |sup, sub| (sup & sub) == sub || matches!((expand_stages(sup), expand_stages(sub)), (Some(a), Some(b)) if (a & b) == b);
    let acc_cov = |sup, sub| (sup & sub) == sub || matches!((expand_access(sup), expand_access(sub)), (Some(a), Some(b)) if (a & b) == b);
    let mut subsumed = 0;
    let max_sub = if tight || tight_v2 { 256 } else { 64 };
    if (2..=max_sub).contains(&mem.len()) {
        let mut k = 0;
        while k < mem.len() {
            let sub = mem[k];
            if (0..mem.len()).any(|j| j != k && stage_cov(mem[j].ss, sub.ss) && stage_cov(mem[j].ds, sub.ds) && acc_cov(mem[j].sa, sub.sa) && acc_cov(mem[j].da, sub.da)) {
                mem.remove(k);
                subsumed += 1;
            } else { k += 1; }
        }
    }
    let before = mem.len();
    if tight_v2 && mem.len() >= 2 {
        let mut i = 0;
        while i < mem.len() {
            let mut j = i + 1;
            while j < mem.len() {
                let (a, b) = (mem[i], mem[j]);
                if a.ss == b.ss {
                    if let Some(ca) = covering_access(a.sa, b.sa)
                        && can_merge_other_v2(a.ds, a.da, b.ds, b.da)
                    {
                        mem[i] = MemB { ss: a.ss, sa: ca, ds: a.ds | b.ds, da: a.da | b.da };
                        mem.remove(j);
                        continue;
                    }
                }
                if a.ds == b.ds {
                    if let Some(ca) = covering_access(a.da, b.da)
                        && can_merge_other_v2(a.ss, a.sa, b.ss, b.sa)
                    {
                        mem[i] = MemB { ss: a.ss | b.ss, sa: a.sa | b.sa, ds: a.ds, da: ca };
                        mem.remove(j);
                        continue;
                    }
                }
                j += 1;
            }
            i += 1;
        }
    }
    (subsumed, before - mem.len())
}
