//! Ported from vodka (<https://github.com/skuza-oss/vodka>, GPL-3.0 like this project),
//! `crates/larp-shader/src/emit/sites.rs` at e71f45a.
//! A candidate body's checks: entered at C, left at J, no walk state of its own, and the
//! commit decision the table names.
use super::types::{Body, Commit, Meaning, Site};
use super::walk::block_at;
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};

/// A body's instructions in the program as built: from C (block, index) up to J, which is
/// not one of them.
#[derive(Debug, Clone)]
pub(super) struct Range {
    pub(super) c: (usize, usize),
    pub(super) j: (usize, usize),
    /// The blocks holding body instructions (C's and J's among them).
    pub(super) blocks: Vec<bool>,
    /// The compare that decides the commit (block, index).
    pub(super) compare: (usize, usize),
}

impl Range {
    pub(super) fn contains(&self, b: usize, i: usize) -> bool {
        self.blocks[b] && (b != self.c.0 || i >= self.c.1) && (b != self.j.0 || i < self.j.1)
    }

    /// Whether the phis of block `b` are the body's: C's block is entered from the walk.
    pub(super) fn phis(&self, b: usize) -> bool {
        self.blocks[b] && b != self.c.0
    }
}

/// The meanings a site may give: a site without a body only the hit, zero and the
/// committed t, and no field loads (its query gives no more); a body's candidate registers
/// no committed t, and exactly one candidate node pointer to the triangle. Each register
/// has one meaning: no output twice, no candidate register twice, none both (an output
/// takes its value at E where the query misses, and the edge into the body writes the
/// candidate registers), and the decision register is no output (the body writes it). It
/// may be a candidate register: the body computes the decision from its candidates, and J
/// reads the value the body leaves at J ([`commit_check`]), whatever the register held at C.
pub(super) fn meanings_check(site: &Site) -> Result<(), String> {
    use Meaning::*;
    let bad = match &site.body {
        // A query with no candidate loop still gives every committed value (vodka's own
        // substitution refuses these and replaces such programs in HLSL); a candidate's t
        // is what it cannot give.
        None => site.outputs.iter().find(|o| o.1 == T).map(|o| o.1),
        Some(body) => site
            .outputs
            .iter()
            .find(|o| o.1 == T)
            .or_else(|| body.candidates.iter().find(|o| o.1 == CommittedTOrEntry))
            .map(|o| o.1),
    };
    if let Some(m) = bad {
        return Err(format!("meanings: {m:?} where this site cannot give it"));
    }
    let twice = |list: &[(u8, Meaning)]| list.iter().enumerate().any(|(i, a)| list[..i].iter().any(|b| b.0 == a.0));
    if twice(site.outputs) {
        return Err("meanings: an output listed twice".into());
    }
    if let Some(body) = &site.body {
        if twice(body.candidates) {
            return Err("meanings: a candidate register listed twice".into());
        }
        if let Some(c) = body.candidates.iter().find(|c| site.output(Reg::V(c.0))) {
            return Err(format!("meanings: v{} is both an output and a candidate register", c.0));
        }
        if site.output(Reg::V(body.decision)) {
            return Err("meanings: the decision register is an output".into());
        }
        if body.candidates.iter().filter(|c| c.1 == Hit).count() != 1 {
            return Err("meanings: not exactly one candidate triangle pointer".into());
        }
    }
    Ok(())
}

/// The instruction at `offset`, if exactly one has it: (block, index).
pub(super) fn unique_inst(p: &Program, offset: usize) -> Option<(usize, usize)> {
    let mut at = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| block.insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
        .filter(|(_, _, inst)| inst.machine.offset == offset)
        .map(|(b, i, _)| (b, i));
    let first = at.next()?;
    at.next().is_none().then_some(first)
}

/// The checks of a body: from C to J it is entered only at C and left only to J,
/// inside the walk; it holds no node test and no LDS access; it writes its decision
/// register and no output register. Its instructions.
pub(super) fn check_body(site: &Site, body: &Body, p: &Program, w: &[bool]) -> Result<Range, String> {
    // (a block's first instruction may be one the IR drops, `s_nop`: then the block's start)
    let at = |o: usize| unique_inst(p, o).or_else(|| block_at(p, o).map(|b| (b, 0)));
    let c = at(body.c).ok_or("body: no single instruction or block at C")?;
    let j = at(body.j).ok_or("body: no single instruction or block at J")?;
    if !w[c.0] || !w[j.0] {
        return Err("body: C or J outside the walk".into());
    }
    if block_at(p, site.entry).is_some_and(|e| e == c.0 || e == j.0) {
        return Err("body: C or J in E's block".into());
    }
    let mut blocks = vec![false; p.blocks.len()];
    blocks[c.0] = true;
    if c.0 == j.0 {
        if j.1 <= c.1 {
            return Err("body: J before C in one block".into());
        }
    } else {
        let mut work: Vec<usize> = p.blocks[c.0].exit.successors();
        while let Some(b) = work.pop() {
            if b == c.0 {
                return Err("body: a way back to C inside the body".into());
            }
            if !blocks[b] {
                blocks[b] = true;
                if b != j.0 {
                    work.extend(p.blocks[b].exit.successors());
                }
            }
        }
        if !blocks[j.0] {
            return Err("body: J is not reached from C".into());
        }
        for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| blocks[*b]) {
            if !w[b] {
                return Err("body: it leaves the walk".into());
            }
            if b != c.0 && block.preds.iter().any(|&q| !blocks[q]) {
                return Err("body: entered other than at C".into());
            }
        }
    }
    let mut range = Range { c, j, blocks, compare: (0, 0) };
    let r = &range;
    let waterfall = allowed_waterfall_ops(p, &range);
    let insts = || {
        p.blocks.iter().enumerate().flat_map(move |(b, block)| {
            block.insts.iter().enumerate().filter(move |(i, _)| r.contains(b, *i)).map(|(_, inst)| inst)
        })
    };
    for inst in insts() {
        let at = inst.machine.offset;
        if inst.name().starts_with("image_bvh") {
            return Err(format!("body: a node test at {at:#x}"));
        }
        if matches!(inst.fields, Fields::Ds { .. }) {
            return Err(format!("body: an LDS access at {at:#x}"));
        }
        // (on the host the lanes in a body need not share a candidate, as the console's
        // did; allow only read-only descriptor loads paired with a verified waterfall or
        // a per-lane OwnLane descriptor index read)
        if matches!(inst.fields, Fields::Smem { .. }) && !waterfall.smem.contains(&at) {
            return Err(format!("body: a scalar load at {at:#x}"));
        }
        if across_lanes(inst) && !waterfall.rfl.contains(&at) {
            return Err(format!("body: a cross-lane operation at {at:#x} ({})", inst.name()));
        }
        if let Some(&(r, _)) = inst.writes.iter().find(|w| site.output(w.0)) {
            return Err(format!("body: it writes the output {r:?} at {at:#x}"));
        }
    }
    if !insts().any(|i| i.write(Reg::V(body.decision)).is_some()) {
        return Err("body: it does not write its decision register".into());
    }
    range.compare = commit_check(body, p, &range)?;
    Ok(range)
}

/// Verified waterfall and descriptor-table `v_readfirstlane_b32` / `s_load` ops in a body.
#[derive(Default)]
struct WaterfallOps {
    rfl: std::collections::HashSet<usize>,
    smem: std::collections::HashSet<usize>,
}

/// Finds `v_readfirstlane_b32` and read-only `s_load*` instructions inside `range` that are
/// either:
/// 1. Part of a single-block DXC descriptor waterfall loop (`v_readfirstlane_b32 s_idx, v_idx`,
///    `v_cmpx_eq_u32 exec, s_idx, v_idx`, `s_load* ..., soff=s_idx`, `s_andn2_wrexec*`,
///    `s_cbranch_execnz` back to the loop block). Every active lane runs with its own descriptor.
/// 2. A bare `v_readfirstlane_b32 s_idx, v_idx` whose every reachable read before overwrite
///    (strictly inside `range`, never escaping past J) is either a read-only `s_load*`
///    `soffset` (not `base`) or a non-cross-lane VALU instruction. The cut replaces such bare
///    reads with `Op::OwnLane { source: v_idx }`, giving every lane its own value.
fn allowed_waterfall_ops(p: &Program, range: &Range) -> WaterfallOps {
    let mut out = WaterfallOps::default();
    let soff_code = |inst: &Inst| match &inst.fields {
        Fields::Smem { soffset: Operand::Scalar { code, .. }, .. } => Some(*code),
        _ => None,
    };
    let base_has = |inst: &Inst, s: u8| match &inst.fields {
        Fields::Smem { base: Operand::Scalar { code, dwords }, .. } => (*code..*code + *dwords).contains(&s),
        _ => false,
    };
    let is_sload = |inst: &Inst| matches!(inst.fields, Fields::Smem { .. }) && inst.name().starts_with("s_load_dword");
    let bare_rfl_uses = |start_b: usize, start_pos: usize, s_idx: u8| -> Option<Vec<usize>> {
        let mut sloads = Vec::new();
        let mut saw_use = false;
        let mut visited = std::collections::HashSet::new();
        let mut work = vec![(start_b, start_pos)];
        while let Some((cb, start_i)) = work.pop() {
            let block = &p.blocks[cb];
            let mut killed = false;
            for (i, inst) in block.insts.iter().enumerate().skip(start_i) {
                if cb == range.j.0 && i >= range.j.1 {
                    return None;
                }
                if inst.read(Reg::S(s_idx)).is_some() {
                    if is_sload(inst) && soff_code(inst) == Some(s_idx) && !base_has(inst, s_idx) {
                        sloads.push(inst.machine.offset);
                        saw_use = true;
                    } else if matches!(inst.fields, Fields::Valu(_)) && !across_lanes(inst) {
                        saw_use = true;
                    } else {
                        return None;
                    }
                }
                if inst.write(Reg::S(s_idx)).is_some() {
                    killed = true;
                    break;
                }
            }
            if killed {
                continue;
            }
            if cb == range.j.0 {
                return None;
            }
            for succ in block.exit.successors() {
                if !range.blocks[succ] {
                    return None;
                }
                if visited.insert(succ) {
                    work.push((succ, 0));
                }
            }
        }
        saw_use.then_some(sloads)
    };
    for (b, block) in p.blocks.iter().enumerate() {
        if !range.blocks[b] {
            continue;
        }
        let in_body: Vec<(usize, &Inst)> = block
            .insts
            .iter()
            .enumerate()
            .filter(|(i, _)| range.contains(b, *i))
            .collect();
        let is_self_waterfall = b != range.c.0
            && b != range.j.0
            && block.exit.successors().contains(&b)
            && in_body.len() >= 4
            && in_body.last().is_some_and(|(_, i)| i.name() == "s_cbranch_execnz")
            && in_body.iter().any(|(_, i)| i.name().starts_with("s_andn2_wrexec"));
        if is_self_waterfall {
            let mut rfl_dst: Option<(u8, u8)> = None;
            let mut cmpx_ok = false;
            for &(_, inst) in &in_body {
                if inst.name() == "v_readfirstlane_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && let (Some(Operand::Scalar { code, dwords: 1 }), Some(Operand::Vector { reg, dwords: 1 })) =
                        (v.dst, v.src.first())
                {
                    rfl_dst = Some((code, *reg));
                    out.rfl.insert(inst.machine.offset);
                } else if let Some((s, vreg)) = rfl_dst
                    && inst.name() == "v_cmpx_eq_u32"
                    && let Fields::Valu(v) = &inst.fields
                    && v.src.contains(&Operand::Scalar { code: s, dwords: 1 })
                    && v.src.contains(&Operand::Vector { reg: vreg, dwords: 1 })
                {
                    cmpx_ok = true;
                }
                if cmpx_ok && is_sload(inst) && rfl_dst.is_some_and(|(s, _)| soff_code(inst) == Some(s)) {
                    out.smem.insert(inst.machine.offset);
                }
            }
            if !cmpx_ok {
                for &(_, inst) in &in_body {
                    out.rfl.remove(&inst.machine.offset);
                    out.smem.remove(&inst.machine.offset);
                }
            }
            continue;
        }
        // Bare `v_readfirstlane_b32 s_idx, v_idx` feeding only VALU or `s_load* soff=s_idx`.
        for &(pos, inst) in &in_body {
            if inst.name() != "v_readfirstlane_b32" {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else { continue };
            let (Some(Operand::Scalar { code: s_idx, dwords: 1 }), Some(Operand::Vector { dwords: 1, .. })) =
                (v.dst, v.src.first())
            else {
                continue;
            };
            if let Some(sloads) = bare_rfl_uses(b, pos + 1, s_idx) {
                out.rfl.insert(inst.machine.offset);
                out.smem.extend(sloads);
            }
        }
    }
    out
}

/// Whether `inst` makes a lane's value from other lanes': a cross-lane read (DPP, lane reads
/// and writes, permutes, a lane count), a lane mask turned into a number, a sample whose
/// level of detail comes from neighbouring lanes.
pub(super) fn across_lanes(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_some()
                || ["v_readlane", "v_readfirstlane", "v_writelane", "v_permlane", "v_mbcnt"].iter().any(|p| name.starts_with(p))
        }
        Fields::Sop { .. } => {
            ["s_bcnt", "s_ff0", "s_ff1", "s_flbit", "s_quadmask", "s_wqm", "s_bitreplicate"].iter().any(|p| name.starts_with(p))
        }
        Fields::Image { .. } => {
            let tokens: Vec<&str> = name.split('_').collect();
            (name.starts_with("image_sample") || name.starts_with("image_gather4"))
                && !tokens.iter().any(|t| matches!(*t, "l" | "lz" | "d" | "cd"))
        }
        _ => false,
    }
}

/// J: the walk after J takes the candidate's triangle pointer (its candidate
/// register of meaning [`Meaning::Hit`]) by a select whose lane mask is a compare of the
/// decision register's value at J with a constant, under J's EXEC; which side of the select
/// the candidate is on and the compare's kind give the values that commit, which must be the
/// table's. The candidate's pointer is the one the edge into the body gives: neither the body
/// nor the walk from J to the select writes it.
pub(super) fn commit_check(body: &Body, p: &Program, range: &Range) -> Result<(usize, usize), String> {
    let Some(&(cand, _)) = body.candidates.iter().find(|c| c.1 == Meaning::Hit) else {
        return Err("commit: no candidate triangle pointer".into());
    };
    let (jb, ji) = range.j;
    let insts = &p.blocks[jb].insts;
    let mut select = None;
    for (k, inst) in insts.iter().enumerate().skip(ji) {
        if inst.name() == "v_cndmask_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src[..2].contains(&Operand::Vector { reg: cand, dwords: 1 })
        {
            select = Some((k, inst, v));
            break;
        }
        let exec = inst.write(Reg::S(EXEC)).is_some() || p.wave64 && inst.write(Reg::S(EXEC + 1)).is_some();
        if inst.write(Reg::V(cand)).is_some() || exec {
            return Err(format!("commit: J's block writes the candidate pointer or EXEC at {:#x} before its select", inst.machine.offset));
        }
    }
    let Some((k, select, v)) = select else {
        return Err("commit: no select of the candidate's triangle pointer in J's block from J on".into());
    };
    let plain = |v: &crate::gfx10::Valu| v.abs == 0 && v.neg == 0 && v.opsel == 0 && !v.clamp && v.omod == 0 && v.sdwa.is_none() && v.dpp.is_none();
    let this = Operand::Vector { reg: cand, dwords: 1 };
    if !plain(v) || v.src[0] == v.src[1] {
        return Err(format!("commit: the select at {:#x} is not a plain choice of the candidate's pointer", select.machine.offset));
    }
    // (true: the candidate where the mask is set)
    let on_set = v.src[1] == this;
    let mask = match v.src.get(2) {
        Some(&Operand::Scalar { code, .. }) => Reg::S(code),
        _ => Reg::S(crate::ir::VCC),
    };
    let Some((cb, ci, cmp)) = mask_maker(p, select, mask) else {
        return Err(format!("commit: the mask of the select at {:#x} is not an instruction's", select.machine.offset));
    };
    let Fields::Valu(cv) = &cmp.fields else {
        return Err("commit: the select's mask is not a compare".into());
    };
    let eq = match cmp.name() {
        "v_cmp_eq_u32" | "v_cmp_eq_i32" => true,
        "v_cmp_ne_u32" | "v_cmp_ne_i32" => false,
        _ => return Err(format!("commit: the select's mask comes from {} at {:#x}, not an equality compare", cmp.name(), cmp.machine.offset)),
    };
    let d = Operand::Vector { reg: body.decision, dwords: 1 };
    let value = match &cv.src[..] {
        [a, c] | [c, a] if *a == d && plain(cv) => constant(c),
        _ => None,
    };
    let Some(value) = value else {
        return Err(format!("commit: the compare at {:#x} is not of the decision register with a constant", cmp.machine.offset));
    };
    // The decision register's value the compare reads is the one at J.
    let read = cmp.read(Reg::V(body.decision)).ok_or("commit: the compare does not read the decision register")?;
    let at_j = if (cb, ci) == range.j {
        true
    } else if cb == jb && ci > ji && ci < k {
        !insts[ji..ci].iter().any(|i| i.write(Reg::V(body.decision)).is_some())
    } else {
        range.contains(cb, ci) && body_value_at_j(p, range, Reg::V(body.decision)) == Some(read)
    };
    if !at_j {
        return Err(format!("commit: the compare at {:#x} does not read the decision register's value at J", cmp.machine.offset));
    }
    // (the candidate's pointer as the edge into the body gives it)
    if range_insts(p, range).any(|i| i.write(Reg::V(cand)).is_some()) {
        return Err("commit: the body writes the candidate's triangle pointer".into());
    }
    let commit = if eq == on_set { Commit::Eq(value) } else { Commit::Ne(value) };
    if commit != body.commit {
        return Err(format!("commit: the walk commits where the decision register is {commit:?}, the table says {:?}", body.commit));
    }
    Ok((cb, ci))
}

/// The instruction that makes the lane mask `select` reads at `mask`: in wave64 the one
/// that writes both dwords.
pub(super) fn mask_maker<'a>(p: &'a Program, select: &Inst, mask: Reg) -> Option<(usize, usize, &'a Inst)> {
    let low = select.read(mask)?;
    let high = match (p.wave64, mask) {
        (true, Reg::S(c)) => Some(select.read(Reg::S(c + 1))?),
        _ => None,
    };
    p.blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| block.insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
        .find(|(_, _, inst)| inst.writes.iter().any(|w| w.1 == low))
        .filter(|(_, _, inst)| high.is_none_or(|h| inst.writes.iter().any(|w| w.1 == h)))
}

/// The body's instructions.
pub(super) fn range_insts<'a>(p: &'a Program, range: &'a Range) -> impl Iterator<Item = &'a Inst> + 'a {
    p.blocks.iter().enumerate().flat_map(move |(b, block)| {
        block.insts.iter().enumerate().filter(move |(i, _)| range.contains(b, *i)).map(|(_, inst)| inst)
    })
}

/// The value register `r` holds at a body's J where the body wrote it on the way from C
/// (the value of a write or of a phi of the body's); `None` where it holds what entered C.
/// (A block without a phi of `r` has the same value of it from each predecessor.)
pub(super) fn body_value_at_j(p: &Program, range: &Range, r: Reg) -> Option<Value> {
    let (mut b, mut end) = range.j;
    for _ in 0..p.blocks.len() {
        let from = if b == range.c.0 { range.c.1 } else { 0 };
        if let Some(v) = p.blocks[b].insts[from..end.max(from)].iter().rev().find_map(|i| i.write(r)) {
            return Some(v);
        }
        if !range.phis(b) {
            return None;
        }
        if let Some(ph) = p.blocks[b].phis.iter().find(|ph| ph.reg == r) {
            return Some(ph.value);
        }
        b = *p.blocks[b].preds.first()?;
        end = p.blocks[b].insts.len();
    }
    None
}

/// The value of an integer constant operand.
pub(super) fn constant(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some((192 - i32::from(c)) as u32),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir;

    #[test]
    fn bare_rfl_without_sload_and_unpaired_sload_are_refused() {
        // v_readfirstlane_b32 s12, v0 (no s_load using s12) -> refused
        let bare_rfl: [u32; 2] = [0x7E18_0500, 0xBF81_0000];
        let code: Vec<u8> = bare_rfl.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 8).expect("builds");
        let range = Range { c: (0, 0), j: (0, 1), blocks: vec![true; p.blocks.len()], compare: (0, 0) };
        let wf = allowed_waterfall_ops(&p, &range);
        assert!(wf.rfl.is_empty(), "bare rfl without s_load must not be allowed");
        assert!(wf.smem.is_empty());

        // s_load_dwordx4 s[4:7], s[0:1], 0 (no matching rfl or waterfall loop) -> refused
        let sload: [u32; 3] = [0xF408_0100, 0xFA00_0000, 0xBF81_0000];
        let code: Vec<u8> = sload.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 8).expect("builds");
        let range = Range { c: (0, 0), j: (0, 1), blocks: vec![true; p.blocks.len()], compare: (0, 0) };
        let wf = allowed_waterfall_ops(&p, &range);
        assert!(wf.rfl.is_empty());
        assert!(wf.smem.is_empty(), "unpaired s_load must not be allowed");
    }

    #[test]
    fn bare_rfl_feeding_sload_soffset_is_allowed() {
        // v_readfirstlane_b32 s4, v0; s_load_dwordx4 s[4:7], s[0:1], s4; s_endpgm
        let words: [u32; 4] = [
            0x7E08_0500, // 0x0: v_readfirstlane_b32 s4, v0
            0xF408_0100, 0x0800_0000, // 0x4: s_load_dwordx4 s[4:7], s[0:1], s4
            0xBF81_0000,
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 8).expect("builds");
        let range = Range { c: (0, 0), j: (0, 2), blocks: vec![true; p.blocks.len()], compare: (0, 0) };
        let wf = allowed_waterfall_ops(&p, &range);
        assert!(wf.rfl.contains(&0x0));
        assert!(wf.smem.contains(&0x4));
    }
}
