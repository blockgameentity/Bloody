//! Lane masks read as data: the wave's real word beside each lane's own bit.
//!
//! The emitter keeps a lane mask (EXEC, VCC, a compare's SGPR pair and what mask operations make of
//! them) as the lane's own 0/1, which is all a guard or a branch needs. An instruction that reads the
//! mask as a *number* needs the console's 32 or 64 bits: `s_ff1_i32_b32 s4, (s84 & exec)` then
//! `v_readlane_b32 s4, v82, s4` (the first remaining lane of a waterfall, 824 wave32 programs of the
//! title), `s_bcnt1_i32_b32` of a saved EXEC, SCC of a mask operation read by `s_cselect_b32`. On the
//! lane's bit those answered lane 0, 0 or 1, and the lane's own SCC: an election of lane 0 where lane
//! 0 was off, a count of one, a waterfall reading a lane that was not in it
//! (`shadowmask:CS_TraceShadowRays_*`, `CS_GenerateShadowMasks_*`, `hair_resolve:CS_ResolveToGBuffer*`,
//! `TAA2:CS_TAA2_Resolve`). Before this only `s_bcnt1_i32_b64` had an answer of its own.
//!
//! [`MaskWords::plan`] finds the reads as data and follows each mask back by value through mask
//! operations and phis. A compare or saved EXEC in that set is balloted where it is written, while
//! every lane of EXEC is together, and the words are kept in variables beside the registers (the read
//! often runs in a branch narrowed to one lane, where a ballot would see one lane). A mask operation
//! combines its operands' words with the same operation: exact, and no ballot of its own.
//!
//! On a host of 32 lanes a wave64's ballot is two subgroups' and needs a cross-half exchange. Where
//! the read stands at a uniform point of the exact plan (`lane_exact.rs`) and structurisation knows
//! the mask's lane bit, the one exchange is made there instead of one per write of the mask
//! (`VICTORY_BCNT_SITE=0`, keyed: always at the writes).

use victory_shader::gfx10::{Fields, NULL, Operand};
use victory_shader::ir::{EXEC, Inst, Program, Reg, Value};
use victory_shader::structure::{Atom, Bool, Structured};
use victory_spirv::builder::Builder;
use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::BuiltIn;
use victory_spirv::module::Id;

use super::Emitter;

/// `(block, instruction)`.
type Site = (usize, usize);

/// The plan and state of one translation (see the module comment).
#[derive(Default)]
pub(crate) struct MaskWords {
    /// Masks (low dword's value) whose words are kept from their write on.
    needed: HashSet<Value>,
    /// Instructions reading masks as data: the operands' registers.
    uses: HashMap<Site, Vec<u8>>,
    /// Mask operations whose SCC is read as data.
    scc: HashSet<Site>,
    /// Of both, those balloted where they stand.
    pub(super) here: HashSet<Site>,
    /// `(low word, high word, holds a mask)` of each register `needed` names.
    pub(super) vars: HashMap<u8, (Id, Id, Id)>,
    /// Moves of half a mask that read its word ([`super::mask_halves`]).
    pub(super) halves: HashSet<Site>,
    /// By low register: `(low, high)` word still the mask's, each for itself.
    pub(super) half_holds: HashMap<u8, (Id, Id)>,
    /// Register words of the instruction being emitted that are not the lane's bit.
    over: Vec<(Reg, Id)>,
    /// Words the instruction being emitted makes: `(result, for SCC too)`.
    made: Option<(Id, Id)>,
    /// A block's phis copy registers onto themselves: their words stay.
    keep: bool,
    /// Set while a guarded carry is written by some lanes only.
    hold: bool,
}

/// The operation of a lane-width mask instruction, less `_saveexec`/`_wrexec`.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Form {
    Plain,
    SaveExec,
    WrExec,
}

/// `s_and_b64` -> (`and`, plain) where the suffix is the program's mask width.
pub(super) fn mask_op(name: &str, wave64: bool) -> Option<(&str, Form)> {
    let op = name.strip_prefix("s_")?.strip_suffix(if wave64 { "_b64" } else { "_b32" })?;
    let (f, form) = match (op.strip_suffix("_saveexec"), op.strip_suffix("_wrexec")) {
        (Some(f), _) => (f, Form::SaveExec),
        (_, Some(f)) => (f, Form::WrExec),
        _ => (op, Form::Plain),
    };
    matches!(
        f,
        "mov" | "not" | "wqm" | "cselect" | "and" | "or" | "xor" | "andn2" | "orn2" | "andn1" | "orn1" | "nand" | "nor" | "xnor"
    )
    .then_some((f, form))
}

/// A scalar instruction that moves or combines masks at any width (half a wave64 mask moved by
/// `s_mov_b32` stays the lane's bit), not a read as data.
fn keeps_bits(name: &str) -> bool {
    mask_op(name, true).or_else(|| mask_op(name, false)).is_some()
        || name.starts_with("s_cmov")
        || name.starts_with("s_quadmask")
}

fn scalar_code(op: &Operand) -> Option<u8> {
    match *op {
        Operand::Scalar { code, .. } if code != NULL => Some(code),
        _ => None,
    }
}

impl MaskWords {
    /// `at_site(block, instruction, register)`: the mask read there can be balloted there.
    pub(crate) fn plan(ir: &Program, st: &Structured, at_site: impl Fn(usize, usize, u8) -> bool) -> Self {
        let mut plan = Self { halves: super::mask_halves::read_as_numbers(ir, st), ..Self::default() };
        let low = |v: Value| if st.masks.contains_key(&v) { Some(v) } else { st.highs.get(&v).copied() };
        let mut defs: HashMap<Value, Site> = HashMap::default();
        let mut phis: HashMap<Value, (Reg, Vec<Value>)> = HashMap::default();
        let mut scc_data: HashSet<Value> = HashSet::default();
        for (bi, block) in ir.blocks.iter().enumerate() {
            for phi in &block.phis {
                phis.insert(phi.value, (phi.reg, phi.args.clone()));
                if phi.reg == Reg::Scc {
                    scc_data.extend(phi.args.iter().copied());
                }
            }
            for (ii, inst) in block.insts.iter().enumerate() {
                defs.extend(inst.writes.iter().map(|&(_, v)| (v, (bi, ii))));
                if !inst.name().starts_with("s_cbranch") {
                    scc_data.extend(inst.read(Reg::Scc));
                }
            }
        }
        // What each read needs, by site.
        let mut wants: Vec<(Site, Vec<Value>)> = Vec::new();
        for (bi, block) in ir.blocks.iter().enumerate() {
            for (ii, inst) in block.insts.iter().enumerate() {
                let name = inst.name();
                let src = match &inst.fields {
                    Fields::Sop { src, .. } => src.as_slice(),
                    Fields::Valu(v) if name == "v_mbcnt_lo_u32_b32"
                        || (ir.wave64 && name == "v_mbcnt_hi_u32_b32") => &v.src[..1],
                    _ => continue,
                };
                let masks: Vec<(u8, Value)> = src
                    .iter()
                    .filter_map(scalar_code)
                    .filter_map(|c| Some((c, low(inst.read(Reg::S(c))?)?)))
                    .collect();
                let scc = inst.write(Reg::Scc).is_some_and(|v| scc_data.contains(&v));
                let site = (bi, ii);
                let mut codes: Vec<u8> = Vec::new();
                if let Some((f, form)) = mask_op(name, ir.wave64) {
                    if !scc || matches!(f, "mov" | "cselect") || (masks.is_empty() && form == Form::Plain) {
                        continue;
                    }
                    plan.scc.insert(site);
                    codes.extend(result_code(inst, form));
                } else {
                    // A compare for equality is the lane's own at a branch (`structure::conds`).
                    let lane_compare = name.starts_with("s_cmp_") && !scc && {
                        let width = if ir.wave64 { "64" } else { "32" };
                        ["eq_u", "lg_u"].iter().any(|c| name["s_cmp_".len()..].strip_suffix(width) == Some(*c))
                    };
                    // These two ballot EXEC themselves (`scalar.rs`).
                    let own = matches!(name, "s_ff1_i32_b64" | "s_bcnt1_i32_b64");
                    if (keeps_bits(name) && !plan.halves.contains(&site)) || lane_compare {
                        continue;
                    }
                    codes.extend(masks.iter().map(|m| m.0).filter(|&c| !(own && c == EXEC)));
                    if codes.is_empty() {
                        continue;
                    }
                    plan.uses.insert(site, codes.clone());
                }
                if !codes.is_empty() && codes.iter().all(|&c| at_site(bi, ii, c)) {
                    plan.here.insert(site);
                }
                // EXEC is balloted where it is read.
                wants.push((site, masks.iter().filter(|m| m.0 != EXEC && m.0 != EXEC + 1).map(|m| m.1).collect()));
            }
        }
        let close = |plan: &mut Self, mut work: Vec<Value>| {
            while let Some(v) = work.pop() {
                if !plan.needed.insert(v) {
                    continue;
                }
                if let Some((_, args)) = phis.get(&v) {
                    work.extend(args.iter().copied());
                    continue;
                }
                let Some(&(b, i)) = defs.get(&v) else { continue };
                let inst = &ir.blocks[b].insts[i];
                let (Fields::Sop { src, .. }, Some((_, form))) = (&inst.fields, mask_op(inst.name(), ir.wave64)) else { continue };
                if form == Form::SaveExec {
                    continue;
                }
                work.extend(
                    src.iter()
                        .filter_map(scalar_code)
                        .filter(|&c| c != EXEC && c != EXEC + 1)
                        .filter_map(|c| inst.read(Reg::S(c)))
                        .filter(|v| low(*v).is_some() || phis.contains_key(v)),
                );
            }
        };
        for (site, values) in &wants {
            if !plan.here.contains(site) {
                close(&mut plan, values.clone());
            }
        }
        // A mask kept for another read already costs nothing here.
        for (site, values) in &wants {
            if !values.is_empty() && values.iter().all(|v| plan.needed.contains(v)) {
                plan.here.remove(site);
            }
        }
        plan
    }

    /// Whether the instruction at `site` may ballot a mask: it reads one as a number or writes one that is kept.
    pub(super) fn may_ballot(&self, site: Site, inst: &Inst) -> bool {
        self.uses.contains_key(&site)
            || self.scc.contains(&site)
            || inst.writes.iter().any(|(_, v)| self.needed.contains(v))
    }

    /// The registers `needed` names.
    fn codes(&self, ir: &Program) -> Vec<u8> {
        let mut codes: Vec<u8> = ir
            .blocks
            .iter()
            .flat_map(|b| b.phis.iter().map(|p| (p.reg, p.value)).chain(b.insts.iter().flat_map(|i| i.writes.iter().copied())))
            .filter_map(|(r, v)| match r {
                Reg::S(c) if c != EXEC && self.needed.contains(&v) => Some(c),
                _ => None,
            })
            .collect();
        codes.sort_unstable();
        codes.dedup();
        codes
    }
}

/// The masks of `ir` (low dwords) some instruction reads as a number.
pub(crate) fn read_as_words(ir: &Program, st: &Structured) -> HashSet<Value> {
    MaskWords::plan(ir, st, |_, _, _| false).needed
}

/// The register holding the mask whose "any lane" a mask operation's SCC is.
fn result_code(inst: &Inst, form: Form) -> Option<u8> {
    let Fields::Sop { dst, .. } = &inst.fields else { return None };
    if form == Form::Plain { dst.as_ref().and_then(scalar_code) } else { Some(EXEC) }
}

impl Emitter<'_> {
    /// Entry EXEC in compute contains every invocation that exists. In a
    /// short last wave every lane below the current one still exists. Only
    /// the matching word of EXEC can therefore be treated as all ones.
    pub(crate) fn entry_prefix(&self, inst: &Inst, operand: Operand, high: bool) -> bool {
        let reg = Reg::S(EXEC + u8::from(high));
        self.program.stage == victory_shader::native::HwStage::Cs
            && matches!(operand, Operand::Scalar { code, .. } if Reg::S(code) == reg)
            && inst.read(reg).is_some_and(|v| self.ir.inputs.contains(&(reg, v)))
    }

    /// Plans the words, with the reads balloted where they stand at the exact plan's uniform points.
    pub(crate) fn plan_mask_words(&mut self) {
        let sites = std::env::var_os("VICTORY_BCNT_SITE").is_none_or(|v| v != "0")
            && self.lane_xchg.exact
            && !self.use_machine;
        let plan = MaskWords::plan(self.ir, self.st, |b, i, code| {
            sites && self.lane_xchg.uniform.get(b).copied().unwrap_or(false) && self.plain_mask(b, i, code).is_some()
        });
        self.mask_words = plan;
    }

    /// The diagram of the mask in `code` at an instruction (what it writes there, else what it
    /// reads), over compares, uniform values and joins only: one the lane can answer anywhere.
    fn plain_mask(&self, block: usize, at: usize, code: u8) -> Option<Bool> {
        let inst = self.ir.blocks.get(block)?.insts.get(at)?;
        let get = |r: Reg| if mask_op(inst.name(), self.ir.wave64).is_some() { inst.write(r) } else { inst.read(r) };
        let lo = get(Reg::S(code))?;
        if self.ir.wave64 && self.st.highs.get(&get(Reg::S(code + 1))?) != Some(&lo) {
            return None;
        }
        let mask = *self.st.masks.get(&lo)?;
        let plain = self.st.bools.support(mask).iter().all(|a| matches!(a, Atom::Lane(_) | Atom::Uniform(_) | Atom::Phi(_)));
        plain.then_some(mask)
    }

    /// Declares the kept words, all "not a mask".
    pub(crate) fn init_mask_words(&mut self, b: &mut Builder) {
        let (zero, no) = (b.constant_i32(0), b.constant_bool(false));
        for code in self.mask_words.codes(self.ir) {
            let vars = [self.types.i32_, self.types.i32_, self.types.bool_].map(|ty| self.new_variable(b, ty));
            b.store(vars[0], zero);
            b.store(vars[1], zero);
            b.store(vars[2], no);
            self.mask_words.vars.insert(code, (vars[0], vars[1], vars[2]));
            self.init_half_holds(b, code);
        }
    }

    /// Whether `inst` writes SGPR `code` with a mask whose words are kept.
    pub(crate) fn keeps_mask_words(&self, inst: &Inst, code: u8) -> bool {
        inst.write(Reg::S(code)).is_some_and(|v| self.mask_words.needed.contains(&v))
    }

    /// The phis of a block copy registers onto themselves.
    pub(crate) fn mask_words_at_phis(&mut self, on: bool) {
        self.mask_words.keep = on;
    }

    pub(crate) fn hold_mask_words(&mut self, on: bool) {
        self.mask_words.hold = on;
    }

    /// A register written by anything else holds no mask ([`Self::mask_words_after`] says so again).
    pub(crate) fn clear_mask_words(&mut self, b: &mut Builder, reg: Reg) {
        let Reg::S(code) = reg else { return };
        if self.mask_words.keep || self.mask_words.vars.is_empty() {
            return;
        }
        let pair = if self.ir.wave64 { code.checked_sub(1) } else { None };
        for c in [Some(code), pair].into_iter().flatten() {
            if let Some(&(.., valid)) = self.mask_words.vars.get(&c) {
                let no = b.constant_bool(false);
                b.store(valid, no);
            }
        }
        self.clear_half_holds(b, code);
    }

    /// The console's word of register `reg` at the instruction being emitted, where it reads a mask as data.
    pub(crate) fn mask_word_of(&self, reg: Reg) -> Option<Id> {
        self.mask_words.over.iter().find(|(r, _)| *r == reg).map(|(_, id)| *id)
    }

    /// The wave's mask of the lanes where `bit` holds, as two words (the high one 0 in a wave32).
    fn ballot_words(&mut self, b: &mut Builder, bit: Id) -> (Id, Id) {
        let (u32_, i32_) = (self.types.u32_, self.types.i32_);
        let group = b.constant_u32(super::dpp::SUBGROUP);
        let uvec4 = b.vector(u32_, 4);
        let ballot = b.group_ballot(uvec4, group, bit);
        let zero = b.constant_u32(0);
        if !self.ir.wave64 {
            let (_, word) = self.wave32_ballot(b, ballot);
            return (b.bitcast(i32_, word), b.constant_i32(0));
        }
        let own = b.composite_extract(u32_, ballot, 0);
        let (lo, hi) = if !self.split_wave() {
            (own, b.composite_extract(u32_, ballot, 1))
        } else {
            // This subgroup is one half of the console's wave.
            let other = self.wave_other_word(b, own).unwrap_or(zero);
            match self.interface.builtin(BuiltIn::LocalInvocationIndex).copied() {
                Some(row) => {
                    let index = b.load(u32_, row.variable.id);
                    let c32 = b.constant_u32(32);
                    let half = b.bitwise_and(u32_, index, c32);
                    let lower = b.iequal(self.types.bool_, half, zero);
                    (b.select(u32_, lower, own, other), b.select(u32_, lower, other, own))
                }
                None => (own, zero),
            }
        };
        (b.bitcast(i32_, lo), b.bitcast(i32_, hi))
    }

    /// Register `reg` as it stands, and nothing but the lane's bit of it.
    fn own_bit(&mut self, b: &mut Builder, reg: Reg) -> Id {
        let word = self.load_reg_i32(b, reg);
        let zero = b.constant_i32(0);
        b.inotequal(self.types.bool_, word, zero)
    }

    /// The words of the mask operand `op`.
    fn operand_words(&mut self, b: &mut Builder, inst: &Inst, op: Operand) -> (Id, Id) {
        let code = scalar_code(&op);
        if code == Some(EXEC) {
            let bit = self.own_bit(b, Reg::S(EXEC));
            return self.ballot_words(b, bit);
        }
        let raw = match op {
            Operand::Literal(v) => b.constant_i32(v as i32),
            Operand::Const(c) => b.constant_i32(super::operands::const_value(c)),
            other => {
                let reg = super::operands::register_of(other);
                match inst.read(reg).and_then(|v| self.load_i32(b, v)) {
                    Some(id) => id,
                    None => b.constant_i32(0),
                }
            }
        };
        let raw_hi = if self.ir.wave64 { self.high_dword(b, inst, op) } else { b.constant_i32(0) };
        let Some(&(lo, hi, valid)) = code.and_then(|c| self.mask_words.vars.get(&c)) else {
            return (raw, raw_hi);
        };
        let (i32_, bool_) = (self.types.i32_, self.types.bool_);
        let is_mask = b.load(bool_, valid);
        let (lo, hi) = (b.load(i32_, lo), b.load(i32_, hi));
        (b.select(i32_, is_mask, lo, raw), b.select(i32_, is_mask, hi, raw_hi))
    }

    /// One word of a mask operation.
    fn combine_word(&mut self, b: &mut Builder, f: &str, a: Id, c: Id, scc: Id) -> Id {
        let t = self.types.i32_;
        match f {
            "mov" => a,
            "cselect" => b.select(t, scc, a, c),
            "not" => b.bitwise_not(t, a),
            "wqm" => {
                // Any lane of a quad sets the four.
                let (one, two) = (b.constant_i32(1), b.constant_i32(2));
                let (nibbles, fill) = (b.constant_i32(0x1111_1111), b.constant_i32(15));
                let s = b.shift_right_logical(t, a, one);
                let pair = b.bitwise_or(t, a, s);
                let s = b.shift_right_logical(t, pair, two);
                let quad = b.bitwise_or(t, pair, s);
                let quad = b.bitwise_and(t, quad, nibbles);
                b.imul(t, quad, fill)
            }
            _ => {
                let na = matches!(f, "andn1" | "orn1").then(|| b.bitwise_not(t, a));
                let nc = matches!(f, "andn2" | "orn2").then(|| b.bitwise_not(t, c));
                let (a, c) = (na.unwrap_or(a), nc.unwrap_or(c));
                let r = match f {
                    "and" | "andn1" | "andn2" | "nand" => b.bitwise_and(t, a, c),
                    "or" | "orn1" | "orn2" | "nor" => b.bitwise_or(t, a, c),
                    _ => b.bitwise_xor(t, a, c),
                };
                if matches!(f, "nand" | "nor" | "xnor") { b.bitwise_not(t, r) } else { r }
            }
        }
    }

    /// Before an instruction: the words it reads as data, and those it will make (a destination
    /// may be a source).
    pub(crate) fn mask_words_before(&mut self, b: &mut Builder, inst: &Inst) {
        self.mask_words.over.clear();
        self.mask_words.made = None;
        let site = self.site;
        let here = self.mask_words.here.contains(&site);
        if let Some(codes) = self.mask_words.uses.get(&site).cloned() {
            for code in codes {
                if let Fields::Valu(v) = &inst.fields {
                    let high = inst.name() == "v_mbcnt_hi_u32_b32";
                    if self.entry_prefix(inst, v.src[0], high) {
                        continue;
                    }
                    // HI contributes zero below lane 32. Every lane that
                    // uses its ballot is in the upper subgroup already.
                    if high && code == EXEC + 1 && self.host_lanes == 32 && self.ir.wave64 {
                        let bit = self.own_bit(b, Reg::S(EXEC));
                        let group = b.constant_u32(super::dpp::SUBGROUP);
                        let vec = b.vector(self.types.u32_, 4);
                        let ballot = b.group_ballot(vec, group, bit);
                        let own = b.composite_extract(self.types.u32_, ballot, 0);
                        let word = b.bitcast(self.types.i32_, own);
                        self.mask_words.over.push((Reg::S(code), word));
                        continue;
                    }
                }
                // A dword read on its own may be the high one of its pair.
                let value = inst.read(Reg::S(code));
                let high = value.is_some_and(|v| !self.st.masks.contains_key(&v));
                let base = if high { code - 1 } else { code };
                let (lo, hi) = if here && let Some(bit) = self.plain_mask(site.0, site.1, code).and_then(|m| self.lane_bit(b, m)) {
                    self.ballot_words(b, bit)
                } else {
                    let op = Operand::Scalar { code: base, dwords: 1 };
                    self.operand_words(b, inst, op)
                };
                let (lo, hi) = self.half_alone(b, inst, base, (lo, hi));
                if high {
                    self.mask_words.over.push((Reg::S(code), hi));
                } else {
                    self.mask_words.over.push((Reg::S(code), lo));
                    if self.ir.wave64 {
                        self.mask_words.over.push((Reg::S(code + 1), hi));
                    }
                }
            }
            return;
        }
        let Some((f, form)) = mask_op(inst.name(), self.ir.wave64) else { return };
        let Fields::Sop { dst, src, .. } = &inst.fields else { return };
        let keeps = dst.as_ref().and_then(scalar_code).is_some_and(|c| self.keeps_mask_words(inst, c));
        let scc = self.mask_words.scc.contains(&site) && !here;
        if !keeps && !scc {
            return;
        }
        if form == Form::SaveExec && !scc {
            let bit = self.own_bit(b, Reg::S(EXEC));
            self.mask_words.made = Some(self.ballot_words(b, bit));
            return;
        }
        let (f, src) = (f.to_owned(), src.clone());
        let Some(&first) = src.first() else { return };
        let a = self.operand_words(b, inst, first);
        let exec = Operand::Scalar { code: EXEC, dwords: 2 };
        let second = if form == Form::Plain { src.get(1).copied() } else { Some(exec) };
        let c = match second {
            Some(op) => self.operand_words(b, inst, op),
            None => a,
        };
        let cc = if f == "cselect" { self.load_reg_scc(b) } else { b.constant_bool(false) };
        let lo = self.combine_word(b, &f, a.0, c.0, cc);
        let hi = if self.ir.wave64 { self.combine_word(b, &f, a.1, c.1, cc) } else { b.constant_i32(0) };
        if form == Form::SaveExec && keeps {
            self.keep_words(b, dst.as_ref().and_then(scalar_code), c);
        }
        self.mask_words.made = Some((lo, hi));
    }

    fn keep_words(&mut self, b: &mut Builder, code: Option<u8>, words: (Id, Id)) {
        if let Some(&(lo, hi, valid)) = code.and_then(|c| self.mask_words.vars.get(&c)) {
            b.store(lo, words.0);
            b.store(hi, words.1);
            let yes = b.constant_bool(true);
            b.store(valid, yes);
        }
        self.set_half_holds(b, code);
    }

    /// After an instruction: keeps the words it made, and makes SCC the wave's where it is data.
    pub(crate) fn mask_words_after(&mut self, b: &mut Builder, inst: &Inst) {
        self.mask_words.over.clear();
        if self.mask_words.hold {
            return;
        }
        let site = self.site;
        let made = self.mask_words.made.take();
        let save = matches!(mask_op(inst.name(), self.ir.wave64), Some((_, Form::SaveExec)));
        if self.mask_words.scc.contains(&site) {
            let form = mask_op(inst.name(), self.ir.wave64).map_or(Form::Plain, |m| m.1);
            let words = match made {
                Some(words) => Some(words),
                None => result_code(inst, form)
                    .and_then(|c| self.plain_mask(site.0, site.1, c))
                    .and_then(|m| self.lane_bit_now(b, inst, m))
                    .map(|bit| self.ballot_words(b, bit)),
            };
            if let Some((lo, hi)) = words {
                let any = b.bitwise_or(self.types.i32_, lo, hi);
                let zero = b.constant_i32(0);
                let any = b.inotequal(self.types.bool_, any, zero);
                self.store_bit(b, Reg::Scc, any);
            }
        }
        let kept: Vec<u8> = inst
            .writes
            .iter()
            .filter_map(|&(r, v)| match r {
                Reg::S(c) if c != EXEC && self.mask_words.needed.contains(&v) => Some(c),
                _ => None,
            })
            .collect();
        for code in kept {
            let words = match (made, &inst.fields) {
                // Both wanted: the saved EXEC was kept before the write, which cleared the flag.
                (Some(_), _) if save && self.mask_words.scc.contains(&site) => {
                    if let Some(&(.., valid)) = self.mask_words.vars.get(&code) {
                        let yes = b.constant_bool(true);
                        b.store(valid, yes);
                    }
                    continue;
                }
                (Some(words), _) => words,
                // A compare or carry: the register holds each lane's bit, 0 outside EXEC.
                (None, Fields::Valu(_)) => {
                    let bit = self.own_bit(b, Reg::S(code));
                    self.ballot_words(b, bit)
                }
                // Loaded or computed whole: the register is the word.
                _ => continue,
            };
            self.keep_words(b, Some(code), words);
        }
    }

    /// The lane bit of a mask `inst` has just made, its atoms captured first.
    pub(super) fn lane_bit_now(&mut self, b: &mut Builder, inst: &Inst, mask: Bool) -> Option<Id> {
        self.capture_atoms(b, &inst.writes);
        self.lane_bit(b, mask)
    }
}
