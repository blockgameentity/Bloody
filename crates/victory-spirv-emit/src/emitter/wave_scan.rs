//! Whole-wave exclusive prefix sums: the compiler's `WavePrefixSum` as one
//! `OpGroupNonUniformIAdd` ExclusiveScan per host subgroup and one exchange.
//!
//! The console compiler writes the sum of the lanes before this one over *every* lane of a
//! wave64, masked off or not (`CS_GenerateShaderBinOffsets` and its two siblings, four each):
//!
//! ```text
//!  0 s_or_saveexec_b64 s[2:3], -1
//!  1 v_cndmask_b32     v1, 0, v5, s[2:3]      ; x: lanes outside the old EXEC add 0
//!  2 v_mov_b32         v2, v1
//!  3 v_add_nc_u32      v2, v2, v2 row_shr:1   ; 4, 5, 6: row_shr:2, :4, :8
//!  7 s_mov_b32         exec_lo, 0xffff0000
//!  8 s_mov_b32         exec_hi, 0xffff0000
//!  9 v_permlanex16_b32 v3, v2, -1, -1 fi:1
//! 10 v_add_nc_u32      v2, v3, v2
//! 11 v_readlane_b32    s10, v2, 31
//! 12 s_mov_b32         exec_lo, 0
//! 13 s_mov_b32         exec_hi, -1
//! 14 v_add_nc_u32      v2, s10, v2
//! 15 s_mov_b32         exec_lo, -1
//! 16 s_mov_b32         exec_hi, -1
//! 17 v_sub_nc_u32      v2, v2, v1
//! ```
//!
//! # Proof (all sums modulo 2^32; `x[l]` is `v1` in lane `l`)
//!
//! * After 3..=6 a lane holds `x` summed over itself and the up to 15 lanes below it in its row
//!   of 16. A lane whose source is outside the row adds 0 (bound control) or keeps its register
//!   (no bound control), which is the same value: the instruction's destination is its source.
//! * 9 and 10 run in the upper row of each half and add lane 15 of the lower row, that row's
//!   total. `fi` lets them read it although EXEC excludes it. `v2` is now the inclusive sum
//!   `P[l]` within the 32 lanes of `l`'s half.
//! * 11 reads `P[31]`, the total `T` of lanes 0-31; 14 adds it in lanes 32-63.
//! * 17 takes `x[l]` off again, in all lanes: `v2 = P[l] - x[l] + (l >= 32 ? T : 0)`.
//!
//! `P[l] - x[l]` is the ExclusiveScan of `x` over the host subgroup of 32 that holds the half:
//! the block is one every invocation of the workgroup runs (`lane_exact`), so all 32 are
//! active. `T` is scan plus `x` in lane 31 of the own console wave. It lies in the other
//! subgroup for lanes 32-63, so it goes through the exact exchange, as the read at 11 did.
//!
//! # What the program may still see
//!
//! `x`, EXEC and the word of 11 keep their exact values: those instructions are emitted as ever.
//! Every intermediate of `v2` is overwritten in all lanes by 17 and read only between. The
//! scratch `v3` is no longer written, so its value must be dead ([`scratch_is_dead`]); a
//! later partial write that keeps its old lanes hands the question on to that write's value.
//! Anything that differs from the text above in any operand stays as the console wrote it.
//!
//! `VICTORY_WAVE_SCAN=1` turns the plan on (keyed: it changes the translation). Off by default.

use victory_shader::gfx10::{Dpp, Fields, Operand, Valu};
use victory_shader::ir::{Exit, Inst, Program, Reg, Value};
use victory_spirv::builder::Builder;
use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::BuiltIn;
use victory_spirv::module::Id;
use victory_spirv::ops::Op;

use super::{Emitter, unsupported};
use crate::Error;

type Site = (usize, usize);

/// The scan's own instructions, `s_or_saveexec` to `v_sub`.
const LEN: usize = 18;
/// Vector steps with nothing left to do.
const SKIPPED: [usize; 8] = [2, 3, 4, 5, 6, 9, 10, 14];
const SCRATCH: usize = 9;
const SCRATCH_USE: usize = 10;
const READ: usize = 11;
const END: usize = 17;

#[derive(Clone, Debug)]
struct Scan {
    /// The block, and its `s_or_saveexec`.
    start: Site,
    /// The VGPR of the summed values, and the one of the result.
    x: u8,
    sum: u8,
    /// The result, from the lane read to the last step.
    var: Option<Id>,
}

/// The scans replaced, by where their steps are.
#[derive(Default, Debug)]
pub(crate) struct WaveScan {
    scans: Vec<Scan>,
    skip: HashSet<Site>,
    reads: HashMap<Site, usize>,
    ends: HashMap<Site, usize>,
}

/// A VALU instruction with nothing but its operands (and DPP, which the caller looks at).
fn plain<'a>(inst: &'a Inst, name: &str) -> Option<&'a Valu> {
    let Fields::Valu(v) = &inst.fields else { return None };
    let bare = v.neg == 0
        && v.abs == 0
        && v.neg_hi == 0
        && v.omod == 0
        && !v.clamp
        && v.sdwa.is_none()
        && v.carry.is_none();
    (bare && !inst.lane_free && inst.name() == name).then_some(v)
}

fn vgpr(op: Operand) -> Option<u8> {
    match op {
        Operand::Vector { reg, dwords: 1 } => Some(reg),
        _ => None,
    }
}

const fn v(reg: u8) -> Operand {
    Operand::Vector { reg, dwords: 1 }
}

/// `name dst, src...` with no DPP and no operand select.
fn is_valu(inst: &Inst, name: &str, dst: u8, src: &[Operand]) -> bool {
    plain(inst, name).is_some_and(|i| {
        i.dpp.is_none() && i.opsel == 0 && i.dst == Some(v(dst)) && i.src == src
    })
}

/// `s_mov_b32 <exec half>, <value>`.
fn moves_exec(inst: &Inst, half: u8, value: u32) -> bool {
    let Fields::Sop { dst: Some(Operand::Scalar { code, .. }), src, .. } = &inst.fields else {
        return false;
    };
    let word = match src.as_slice() {
        [Operand::Const(128)] => 0,
        [Operand::Const(193)] => u32::MAX,
        [Operand::Literal(x)] => *x,
        _ => return false,
    };
    inst.name() == "s_mov_b32" && *code == half && word == value
}

/// `v_add_nc_u32 sum, sum, sum row_shr:by` over the whole row.
fn shifts(inst: &Inst, sum: u8, by: u16) -> bool {
    plain(inst, "v_add_nc_u32").is_some_and(|i| {
        i.opsel == 0
            && i.dst == Some(v(sum))
            && i.src == [v(sum), v(sum)]
            && matches!(i.dpp, Some(Dpp::Row { ctrl, row_mask: 0xF, bank_mask: 0xF, .. })
                if ctrl == 0x110 + by)
    })
}

/// The registers `(x, sum)` when `insts` starts with a whole scan.
fn scan_at(insts: &[Inst]) -> Option<(u8, u8)> {
    const EXEC_LO: u8 = 126;
    const EXEC_HI: u8 = 127;
    const UPPER_ROW: u32 = 0xFFFF_0000;
    let i = insts.get(..LEN)?;

    let Fields::Sop { dst: Some(Operand::Scalar { code: saved @ 0..=104, .. }), src, .. } =
        &i[0].fields
    else {
        return None;
    };
    if i[0].name() != "s_or_saveexec_b64" || src.as_slice() != [Operand::Const(193)] {
        return None;
    }

    let mask = plain(&i[1], "v_cndmask_b32")?;
    let x = vgpr(mask.dst?)?;
    let [Operand::Const(128), value, Operand::Scalar { code, .. }] = mask.src.as_slice() else {
        return None;
    };
    vgpr(*value)?;
    if mask.dpp.is_some() || mask.opsel != 0 || code != saved {
        return None;
    }

    let sum = vgpr(plain(&i[2], "v_mov_b32")?.dst?)?;
    let cross = plain(&i[SCRATCH], "v_permlanex16_b32")?;
    let scratch = vgpr(cross.dst?)?;
    // Bit 0 of the operand select is `fi`; bound control (bit 1) never acts, every lane of the
    // source row exists. All nibbles -1: lane 15.
    let crosses = cross.dpp.is_none()
        && cross.opsel & 1 == 1
        && cross.src == [v(sum), Operand::Const(193), Operand::Const(193)];

    let read = plain(&i[READ], "v_readlane_b32")?;
    let Some(low @ Operand::Scalar { code: 0..=105, .. }) = read.dst else { return None };
    let reads = read.dpp.is_none()
        && read.opsel == 0
        && read.src.len() >= 2
        && read.src[0] == v(sum)
        && read.src[1] == Operand::Const(128 + 31);

    let exact = x != sum
        && x != scratch
        && sum != scratch
        && crosses
        && reads
        && is_valu(&i[2], "v_mov_b32", sum, &[v(x)])
        && [1, 2, 4, 8].iter().zip(&i[3..]).all(|(&by, inst)| shifts(inst, sum, by))
        && moves_exec(&i[7], EXEC_LO, UPPER_ROW)
        && moves_exec(&i[8], EXEC_HI, UPPER_ROW)
        && is_valu(&i[SCRATCH_USE], "v_add_nc_u32", sum, &[v(scratch), v(sum)])
        && moves_exec(&i[12], EXEC_LO, 0)
        && moves_exec(&i[13], EXEC_HI, u32::MAX)
        && is_valu(&i[14], "v_add_nc_u32", sum, &[low, v(sum)])
        && moves_exec(&i[15], EXEC_LO, u32::MAX)
        && moves_exec(&i[16], EXEC_HI, u32::MAX)
        && is_valu(&i[END], "v_sub_nc_u32", sum, &[v(sum), v(x)]);
    exact.then_some((x, sum))
}

enum Use {
    /// An operand of the instruction at this site.
    Operand(Site),
    /// The old lanes this value takes over (a write under EXEC, or a join).
    Into(Value),
}

/// Who reads each value.
fn uses(ir: &Program) -> HashMap<Value, Vec<Use>> {
    let mut uses: HashMap<Value, Vec<Use>> = HashMap::default();
    for (bi, block) in ir.blocks.iter().enumerate() {
        for phi in &block.phis {
            for arg in &phi.args {
                uses.entry(*arg).or_default().push(Use::Into(phi.value));
            }
        }
        for (at, inst) in block.insts.iter().enumerate() {
            for (n, &(reg, value)) in inst.reads.iter().enumerate() {
                let kept = (n >= inst.src_reads).then(|| inst.write(reg)).flatten();
                uses.entry(value).or_default().push(match kept {
                    Some(into) => Use::Into(into),
                    None => Use::Operand((bi, at)),
                });
            }
        }
    }
    uses
}

/// Whether no lane of `value` reaches an operand, except the add right after a scan's own
/// permlane (`own`), which reads only lanes that permlane has just written.
fn scratch_is_dead(value: Value, uses: &HashMap<Value, Vec<Use>>, own: &HashSet<Site>) -> bool {
    let mut seen: HashSet<Value> = HashSet::default();
    let mut todo = vec![value];
    while let Some(value) = todo.pop() {
        if !seen.insert(value) {
            continue;
        }
        for u in uses.get(&value).into_iter().flatten() {
            match *u {
                Use::Operand(site) if own.contains(&site) => {}
                Use::Operand(_) => return false,
                Use::Into(next) => todo.push(next),
            }
        }
    }
    true
}

impl WaveScan {
    /// The scans of `ir` in blocks where `uniform` says every invocation of the workgroup comes
    /// by; none without it (no split wave of two 32-lane subgroups, or no exact exchange).
    pub(crate) fn plan(ir: &Program, uniform: Option<&[bool]>) -> Self {
        let Some(uniform) = uniform else { return Self::default() };
        if !std::env::var_os("VICTORY_WAVE_SCAN").is_some_and(|v| v == "1") {
            return Self::default();
        }
        Self::find(ir, uniform)
    }

    pub(super) fn find(ir: &Program, uniform: &[bool]) -> Self {
        let mut plan = Self::default();
        // Registers handed to code out of sight.
        if ir.blocks.iter().any(|b| b.exit == Exit::Indirect) {
            return plan;
        }
        let mut found = Vec::new();
        for (bi, block) in ir.blocks.iter().enumerate() {
            for at in 0..block.insts.len() {
                if let Some((x, sum)) = scan_at(&block.insts[at..]) {
                    found.push(Scan { start: (bi, at), x, sum, var: None });
                }
            }
        }
        if found.is_empty() {
            return plan;
        }
        let uses = uses(ir);
        let own: HashSet<Site> =
            found.iter().map(|s| (s.start.0, s.start.1 + SCRATCH_USE)).collect();
        for scan in found {
            let (block, at) = scan.start;
            let dead = ir.blocks[block].insts[at + SCRATCH]
                .writes
                .iter()
                .all(|&(_, value)| scratch_is_dead(value, &uses, &own));
            if dead && uniform.get(block).copied().unwrap_or(false) {
                plan.scans.push(scan);
            }
        }
        plan.index();
        plan
    }

    /// Fills the site tables from `scans`.
    fn index(&mut self) {
        self.skip.clear();
        self.reads.clear();
        self.ends.clear();
        for (n, scan) in self.scans.iter().enumerate() {
            let (block, at) = scan.start;
            self.skip.extend(SKIPPED.iter().map(|step| (block, at + step)));
            self.reads.insert((block, at + READ), n);
            self.ends.insert((block, at + END), n);
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.scans.is_empty()
    }

    /// Whether the lane read at `site` belongs to a scan (`lane_first.rs` leaves it alone).
    pub(crate) fn reads_at(&self, site: Site) -> bool {
        self.reads.contains_key(&site)
    }
}

impl Emitter<'_> {
    /// Once the exchange is declared: keeps the scans that can use it, and whose skipped steps
    /// nothing else of the translation asks for (an address term is captured as it is written).
    pub(crate) fn settle_wave_scans(&mut self) {
        if self.wave_scan.is_empty() {
            return;
        }
        if self.use_machine
            || self.lane_xchg.var.is_none()
            || self.interface.builtin(BuiltIn::LocalInvocationIndex).is_none()
        {
            self.wave_scan = WaveScan::default();
            return;
        }
        let (ir, terms) = (self.ir, &self.addr_terms);
        self.wave_scan.scans.retain(|scan| {
            let (block, at) = scan.start;
            SKIPPED.iter().all(|step| {
                ir.blocks[block].insts[at + step]
                    .writes
                    .iter()
                    .all(|(_, value)| !terms.contains(value))
            })
        });
        self.wave_scan.index();
    }

    /// Whether the instruction at the current site is a step of a scan that is not run as
    /// written: one with nothing left to do, or the last, which takes the result in every lane.
    pub(crate) fn wave_scan_replaces(&mut self, b: &mut Builder, inst: &Inst) -> bool {
        if self.wave_scan.skip.contains(&self.site) {
            return true;
        }
        let Some(&n) = self.wave_scan.ends.get(&self.site) else { return false };
        let Scan { sum, var, .. } = self.wave_scan.scans[n];
        // The lane read failed: the shader is refused already.
        let Some(var) = var else { return true };
        self.close_guard(b);
        let result = b.load(self.types.u32_, var);
        self.store_i32(b, Reg::V(sum), result);
        self.capture_atoms(b, &inst.writes);
        self.capture_addr_terms(b, &inst.writes);
        true
    }

    /// At a scan's `v_readlane_b32`: the whole scan, kept for its last step. The answer is the
    /// word the instruction reads, the total of lanes 0-31.
    pub(crate) fn wave_scan_low(&mut self, b: &mut Builder, inst: &Inst) -> Option<Result<Id, Error>> {
        let n = *self.wave_scan.reads.get(&self.site)?;
        let low = self.wave_scan_run(b, n);
        Some(low.ok_or_else(|| unsupported(inst)))
    }

    fn wave_scan_run(&mut self, b: &mut Builder, n: usize) -> Option<Id> {
        let (i32_, u32_, bool_) = (self.types.i32_, self.types.u32_, self.types.bool_);
        let x = self.load_reg_i32(b, Reg::V(self.wave_scan.scans[n].x));
        let x = b.bitcast(u32_, x);
        let group = b.constant_u32(super::dpp::SUBGROUP);
        let before = b.group_exclusive_scan(u32_, Op::GroupNonUniformIAdd, group, x);
        let through = b.iadd(u32_, before, x);
        let (_, base, half) = self.wave_slots(b)?;
        let bank = self.publish_exact(b, through)?;
        let last = b.constant_u32(31);
        let from = b.iadd(u32_, base, last);
        let low = self.read_exact(b, bank, from);
        self.finish_exact(b);
        let zero = b.constant_u32(0);
        let upper = b.inotequal(bool_, half, zero);
        let carried = b.select(u32_, upper, low, zero);
        let result = b.iadd(u32_, before, carried);
        let var = self.new_variable(b, u32_);
        b.store(var, result);
        self.wave_scan.scans[n].var = Some(var);
        Some(b.bitcast(i32_, low))
    }
}
