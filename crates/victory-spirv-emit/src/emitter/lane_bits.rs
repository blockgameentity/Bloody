//! A register that holds a lane mask holds this lane's bit: 0 when off, anything else when on.
//!
//! A select, a carry-in, a saved EXEC and a ballot of EXEC all test the register against zero
//! (`v_cndmask_b32 v1, 0, v5, s[2:3]`). Guards do not: they come from structurisation's diagrams.
//! Two kinds of instruction left the console's word or its arithmetic instead of a bit:
//!
//! * a constant written to EXEC (`s_mov_b32 exec_lo, 0xffff0000`): every lane of both halves
//!   found a word that is not zero (or, for `exec_lo = 0`, none did), and `s_or_saveexec_b64
//!   s[2:3], -1` saved that;
//! * the complements of a 0/1 bit: `~1` is not zero, so `s_not_b64 s[2:3], vcc` was on in every
//!   lane; `s_nor`, `s_nand`, `s_xnor`, `s_orn2`, and `s_xor` / `s_andn2` of a bit and `-1`.
//!
//! And `s_and_saveexec_b64 s[2:3], vcc` left VCC in EXEC, not VCC under the old EXEC: the same
//! where a compare under that EXEC made VCC, not for a mask from elsewhere.
//!
//! [`LaneBits::plan`] follows what each mask register can hold and names the instructions whose
//! result cannot be tested against zero. Those write the diagram's bit after their own word. All
//! others are untouched. `s_mov_b32` of one half of a wave64 EXEC changes only that half's lanes.
//!
//! Not covered: arithmetic on constants alone (`s_not_b64` of a literal). Neither EXEC nor a compare is in it,
//! so it may as well be data, and the word stays.
//!
//! `VICTORY_MASK_LANE_BITS=0` (keyed) = the words as they fall.
//! `VICTORY_MASK_LANE_BITS_QUAD=0` (keyed, default on) = do not compute quad-diagram mask bits
//! directly from operands; `1` / unset = where a fixed mask's diagram contains `Atom::Quad(_)`
//! (so `lane_bit_now` returns `None`), compute the lane's bit directly from the instruction's
//! source operands before it writes instead of leaving the raw word.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::gfx10::{Fields, NULL, Operand};
use victory_shader::ir::{EXEC, Inst, Program, Reg, Value};
use victory_shader::structure::{Atom, Bool, Structured};
use victory_spirv::builder::Builder;
use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::module::Id;

use super::Emitter;

/// Emit-time counters for values in `LaneBits::fix` where `lane_bits_after` still got `None`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)] pub(crate) struct SkipCounts {
    pub wqm: u64,
    pub cselect: u64,
    pub word: u64,
    pub quad_bad: u64,
    pub quad_fix_none: u64,
    pub non_sgpr: u64,
    pub other: u64,
}

static SKIP_WQM: AtomicU64 = AtomicU64::new(0);
static SKIP_CSELECT: AtomicU64 = AtomicU64::new(0);
static SKIP_WORD: AtomicU64 = AtomicU64::new(0);
static SKIP_QUAD_BAD: AtomicU64 = AtomicU64::new(0);
static SKIP_QUAD_FIX_NONE: AtomicU64 = AtomicU64::new(0);
static SKIP_NON_SGPR: AtomicU64 = AtomicU64::new(0);
static SKIP_OTHER: AtomicU64 = AtomicU64::new(0);

fn bump_skip(why: &str) {
    let ctr = match why {
        "wqm" => &SKIP_WQM,
        "cselect" => &SKIP_CSELECT,
        "word" | "word_src0" | "word_src1" => &SKIP_WORD,
        "quad_bad" => &SKIP_QUAD_BAD,
        "quad_fix_none" => &SKIP_QUAD_FIX_NONE,
        "non_sgpr" => &SKIP_NON_SGPR,
        _ => &SKIP_OTHER,
    };
    ctr.fetch_add(1, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn reset_skip_counts() {
    for ctr in [&SKIP_WQM, &SKIP_CSELECT, &SKIP_WORD, &SKIP_QUAD_BAD, &SKIP_QUAD_FIX_NONE, &SKIP_NON_SGPR, &SKIP_OTHER] {
        ctr.store(0, Ordering::Relaxed);
    }
}

#[cfg(test)]
pub(crate) fn skip_counts() -> SkipCounts {
    SkipCounts {
        wqm: SKIP_WQM.load(Ordering::Relaxed),
        cselect: SKIP_CSELECT.load(Ordering::Relaxed),
        word: SKIP_WORD.load(Ordering::Relaxed),
        quad_bad: SKIP_QUAD_BAD.load(Ordering::Relaxed),
        quad_fix_none: SKIP_QUAD_FIX_NONE.load(Ordering::Relaxed),
        non_sgpr: SKIP_NON_SGPR.load(Ordering::Relaxed),
        other: SKIP_OTHER.load(Ordering::Relaxed),
    }
}

/// What a mask register can hold, as a set.
type Kind = u8;
/// 0 or 1.
const BIT: Kind = 1;
/// 0 or -1.
const FULL: Kind = 2;
/// A constant that is neither: its bits are the lanes'.
const WORD: Kind = 4;

fn quad_fallback_enabled() -> bool {
    std::env::var_os("VICTORY_MASK_LANE_BITS_QUAD").is_none_or(|v| v != "0")
}

/// Bitwise constant operand value extended to 64 bits (literals zero-extend, inline ints sign-extend).
fn const_mask_u64(op: &Operand, wave64: bool) -> Option<u64> {
    match *op {
        Operand::Literal(w) => Some(u64::from(w)),
        Operand::Const(c @ 128..=192) => Some(u64::from(c - 128)),
        Operand::Const(c @ 193..=208) => {
            let v = (192 - i64::from(c)) as u64;
            Some(if wave64 { v } else { v & 0xFFFF_FFFF })
        }
        _ => None,
    }
}

fn quad_bit_op(b: &mut Builder, bool_: Id, f: &str, a: Id, c: Option<Id>) -> Option<Id> {
    Some(match (f, c) {
        ("mov", _) => a,
        ("not", _) => b.logical_not(bool_, a),
        ("and", Some(c)) => b.logical_and(bool_, a, c),
        ("or", Some(c)) => b.logical_or(bool_, a, c),
        ("xor", Some(c)) => match b.bool_of(c) {
            Some(true) => b.logical_not(bool_, a),
            Some(false) => a,
            None => {
                let nc = b.logical_not(bool_, c);
                b.select(bool_, a, nc, c)
            }
        },
        ("andn2", Some(c)) => {
            let nc = b.logical_not(bool_, c);
            b.logical_and(bool_, a, nc)
        }
        ("andn1", Some(c)) => {
            let na = b.logical_not(bool_, a);
            b.logical_and(bool_, na, c)
        }
        ("orn2", Some(c)) => {
            let nc = b.logical_not(bool_, c);
            b.logical_or(bool_, a, nc)
        }
        ("orn1", Some(c)) => {
            let na = b.logical_not(bool_, a);
            b.logical_or(bool_, na, c)
        }
        ("nand", Some(c)) => {
            let r = b.logical_and(bool_, a, c);
            b.logical_not(bool_, r)
        }
        ("nor", Some(c)) => {
            let r = b.logical_or(bool_, a, c);
            b.logical_not(bool_, r)
        }
        ("xnor", Some(c)) => match b.bool_of(c) {
            Some(true) => a,
            Some(false) => b.logical_not(bool_, a),
            None => {
                let nc = b.logical_not(bool_, c);
                b.select(bool_, a, c, nc)
            }
        },
        _ => return None,
    })
}

/// Values computed before an instruction overwrites its destination.
pub(super) enum Before {
    Half(Id),
    QuadFix(Vec<(Reg, Id)>),
}

#[derive(Default)]
pub(crate) struct LaneBits {
    /// Half writes of EXEC (their value) whose register is read.
    halves: HashSet<Value>,
    /// Low dword of the mask an instruction writes -> the lane's bit of it.
    fix: HashMap<Value, Bool>,
    /// Values in `fix` whose diagram contains `Atom::Quad(_)` and whose sources
    /// can be combined per lane directly (`VICTORY_MASK_LANE_BITS_QUAD=1`).
    quad_fix: HashSet<Value>,
    /// Values in `fix` whose diagram contains `Atom::Quad(_)` that could not enter `quad_fix`
    /// -> reason (`"wqm"`, `"cselect"`, `"word_src0"`, `"word_src1"`, `"quad_bad"`).
    quad_skip: HashMap<Value, &'static str>,
}

fn code_of(op: &Operand) -> Option<u8> {
    match *op {
        Operand::Scalar { code, .. } if code != NULL => Some(code),
        _ => None,
    }
}

/// `s_<op>_b64` / `_b32` at the program's mask width, less `_saveexec` / `_wrexec`, and which.
fn mask_op(name: &str, wave64: bool) -> Option<(&str, &str)> {
    let op = name.strip_prefix("s_")?.strip_suffix(if wave64 { "_b64" } else { "_b32" })?;
    let (f, form) = match op.strip_suffix("_saveexec") {
        Some(f) => (f, "save"),
        None => op.strip_suffix("_wrexec").map_or((op, ""), |f| (f, "wr")),
    };
    ["mov", "not", "wqm", "cselect", "and", "or", "xor", "andn1", "andn2", "orn1", "orn2", "nand", "nor", "xnor"]
        .contains(&f)
        .then_some((f, form))
}

/// Whether `f` of operands of these kinds can be zero in a lane that is on, or not in one that is off.
fn wrong(f: &str, a: Kind, c: Kind) -> bool {
    if matches!(f, "mov" | "wqm" | "cselect") {
        return false;
    }
    if (a | c) & WORD != 0 {
        return true;
    }
    match f {
        "and" | "or" => false,
        // The complemented side must be 0 / -1, or 0 / 1 against 0 / 1.
        "andn2" => c != FULL && (a | c) != BIT,
        "andn1" => a != FULL && (a | c) != BIT,
        "orn2" => c != FULL,
        "orn1" | "not" => a != FULL,
        // The two sides must agree.
        "xor" => (a | c) != BIT && (a | c) != FULL,
        _ => (a | c) != FULL,
    }
}

/// Which wave64 register pairs are one mask, so that a test of the low register against zero says
/// the same as the console's 64 bits.
struct Pairs<'a> {
    defs: HashMap<Value, &'a Inst>,
    phis: HashMap<Value, (usize, &'a [Value])>,
    inputs: HashMap<Value, Reg>,
    words: &'a HashMap<Value, u32>,
    known: HashMap<(Value, Value), bool>,
}

impl<'a> Pairs<'a> {
    fn new(ir: &'a Program, words: &'a HashMap<Value, u32>) -> Self {
        let mut pairs = Pairs {
            defs: HashMap::default(),
            phis: HashMap::default(),
            inputs: ir.inputs.iter().map(|&(r, v)| (v, r)).collect(),
            words,
            known: HashMap::default(),
        };
        for (n, block) in ir.blocks.iter().enumerate() {
            pairs.phis.extend(block.phis.iter().map(|p| (p.value, (n, p.args.as_slice()))));
            for inst in &block.insts {
                pairs.defs.extend(inst.writes.iter().map(|w| (w.1, inst)));
            }
        }
        pairs
    }

    /// The value an `s_mov_b32` of a register copies, back to where it was made.
    fn origin(&self, mut v: Value) -> Value {
        while let Some(inst) = self.defs.get(&v).filter(|i| i.name() == "s_mov_b32")
            && let Fields::Sop { src, .. } = &inst.fields
            && let Some(from) = src.first().and_then(code_of).and_then(|c| inst.read(Reg::S(c)))
        {
            v = from;
        }
        v
    }

    /// Whether `low` and `high` are the two dwords of one mask: one instruction's, the program's
    /// inputs, equal constants, or joins of such pairs. `s2 = -1, s3 = 0` is none: its low dword
    /// says "every lane".
    fn whole(&mut self, low: Value, high: Value) -> bool {
        let key = (self.origin(low), self.origin(high));
        if let Some(&known) = self.known.get(&key) {
            return known;
        }
        // Around a loop the pair is what its other edges make it.
        self.known.insert(key, true);
        let whole = match (self.words.get(&key.0), self.words.get(&key.1)) {
            (Some(l), Some(h)) => l == h,
            (Some(_), None) | (None, Some(_)) => false,
            _ => match (self.phis.get(&key.0).copied(), self.phis.get(&key.1).copied()) {
                (Some((a, l)), Some((b, h))) => a == b && l.iter().zip(h).all(|(&l, &h)| self.whole(l, h)),
                (None, None) => match (self.defs.get(&key.0), self.defs.get(&key.1)) {
                    (Some(a), Some(b)) => std::ptr::eq(*a, *b),
                    (None, None) => matches!(
                        (self.inputs.get(&key.0), self.inputs.get(&key.1)),
                        (Some(Reg::S(l)), Some(Reg::S(h))) if *h == *l + 1
                    ),
                    _ => false,
                },
                _ => false,
            },
        };
        if !whole {
            // What was held whole on the word of this pair is asked again.
            self.known.retain(|_, held| !*held);
        }
        self.known.insert(key, whole);
        whole
    }
}

/// Whether `inst` writes one half of a wave64 EXEC.
fn half_write(inst: &Inst, wave64: bool) -> Option<bool> {
    let Fields::Sop { dst: Some(dst), .. } = &inst.fields else { return None };
    match code_of(dst)? {
        EXEC if wave64 && inst.name() == "s_mov_b32" => Some(false),
        c if c == EXEC + 1 && wave64 && inst.name() == "s_mov_b32" => Some(true),
        _ => None,
    }
}

/// The values whose register some instruction tests or reads as a number: selectors, carries,
/// ballots, scalar compares, the atoms of the diagrams (a joined mask is read from its register),
/// and what those are made of. A guard or a branch reads the diagrams and not the register.
fn observed(ir: &Program, st: &Structured, fix: &HashMap<Value, Bool>, quad_fix: &HashSet<Value>) -> HashSet<Value> {
    let is_exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || ir.wave64 && c == EXEC + 1);
    let mut defs: HashMap<Value, &Inst> = HashMap::default();
    let mut joins: HashMap<Value, &[Value]> = HashMap::default();
    let mut execs: Vec<Value> = Vec::new();
    let mut work: Vec<Value> = st
        .bools
        .atoms()
        .iter()
        .filter_map(|a| match *a {
            Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::Opaque(v) => Some(v),
            _ => None,
        })
        .collect();
    for block in &ir.blocks {
        for phi in &block.phis {
            joins.insert(phi.value, &phi.args);
            execs.extend(is_exec(phi.reg).then_some(phi.value));
        }
        for inst in &block.insts {
            let name = inst.name();
            for &(r, v) in &inst.writes {
                defs.insert(v, inst);
                execs.extend(is_exec(r).then_some(v));
            }
            if mask_op(name, ir.wave64).is_some() || name.starts_with("s_cbranch") || half_write(inst, ir.wave64).is_some() {
                continue;
            }
            // Past `src_reads` is the implicit EXEC, which these two ballot.
            let own = if name.starts_with("v_readfirstlane") || name.starts_with("v_cmpx") { inst.reads.len() } else { inst.src_reads };
            work.extend(inst.reads[..own.min(inst.reads.len())].iter().filter(|(r, _)| matches!(r, Reg::S(_))).map(|r| r.1));
        }
    }
    let mut seen = HashSet::default();
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        work.extend(joins.get(&v).into_iter().flat_map(|a| a.iter().copied()));
        let Some(inst) = defs.get(&v) else { continue };
        if half_write(inst, ir.wave64).is_some() {
            // It keeps the other half's lanes, whoever wrote them.
            work.append(&mut execs);
            work.extend(inst.reads.iter().map(|r| r.1));
        } else if mask_op(inst.name(), ir.wave64).is_some() {
            // The mask `v` is a dword of: a `_saveexec` writes two, the new EXEC and the old one.
            let to_exec = inst.writes.iter().any(|&(r, w)| w == v && is_exec(r));
            let two = inst.name().contains("_saveexec");
            let pair = || {
                let same = move |r| matches!(r, Reg::S(_)) && (!two || is_exec(r) == to_exec);
                inst.writes.iter().filter(move |w| same(w.0)).map(|w| w.1)
            };
            work.extend(pair());
            let saved = two && !to_exec;
            // A result with a bit of its own needs none of its sources, a saved EXEC only EXEC,
            // except a `quad_fix` result which reads its source operands before writing.
            if saved || !pair().any(|w| fix.contains_key(&w)) || pair().any(|w| quad_fix.contains(&w)) {
                let read = |r: Reg| matches!(r, Reg::S(_)) && (!saved || is_exec(r));
                work.extend(inst.reads.iter().filter(|x| read(x.0)).map(|x| x.1));
            }
        }
    }
    seen
}

impl LaneBits {
    pub(crate) fn plan(ir: &Program, st: &Structured, words: &HashMap<Value, u32>) -> Self {
        if std::env::var_os("VICTORY_MASK_LANE_BITS").is_some_and(|v| v == "0") {
            return Self::default();
        }
        let insts = || ir.blocks.iter().flat_map(|b| &b.insts);
        let mut kinds: HashMap<Value, Kind> = HashMap::default();
        let of_word = |w: u32| match w {
            0 => 0,
            u32::MAX => FULL,
            _ => WORD,
        };
        // What an operand's bits are to the lanes. In wave64 a literal has no high dword, an inline
        // integer extends its sign and an inline float is the high dword of a double.
        let of_constant = |op: &Operand| match *op {
            Operand::Literal(w) if ir.wave64 => Some(if w == 0 { 0 } else { WORD }),
            Operand::Const(c) if ir.wave64 => Some(match c {
                128 => 0,
                193 => FULL,
                _ => WORD,
            }),
            Operand::Literal(w) => Some(of_word(w)),
            Operand::Const(c) => Some(of_word(super::operands::const_value(c) as u32)),
            _ => None,
        };
        let mut pairs = Pairs::new(ir, words);
        let halves = insts().any(|i| half_write(i, ir.wave64).is_some());
        let quad_on = quad_fallback_enabled();
        let mut fix = HashMap::default();
        let mut quad_fix = HashSet::default();
        let mut quad_bad = HashSet::default();
        let mut quad_skip: HashMap<Value, &'static str> = HashMap::default();
        for &(_, v) in &ir.inputs {
            kinds.insert(v, BIT);
        }
        // Kinds only grow, so this ends.
        loop {
            let mut changed = false;
            let mut grow = |kinds: &mut HashMap<Value, Kind>, v: Value, k: Kind| {
                let old = kinds.entry(v).or_insert(0);
                changed |= *old | k != *old;
                *old |= k;
            };
            for block in &ir.blocks {
                for phi in &block.phis {
                    let k = phi.args.iter().fold(0, |k, a| k | kinds.get(a).copied().unwrap_or(0));
                    grow(&mut kinds, phi.value, k);
                }
                for inst in &block.insts {
                    let mut kind = |op: &Operand| {
                        if let Some(k) = of_constant(op) {
                            return k;
                        }
                        let Some(low) = code_of(op).and_then(|c| inst.read(Reg::S(c))) else { return BIT };
                        // EXEC written half by half holds the lane's bit (`lane_bits_before`).
                        let high = code_of(op).filter(|&c| ir.wave64 && c != EXEC).and_then(|c| inst.read(Reg::S(c + 1)));
                        if high.is_some_and(|high| !pairs.whole(low, high)) {
                            return WORD;
                        }
                        kinds.get(&low).copied().unwrap_or(BIT)
                    };
                    let (Fields::Sop { dst, src, .. }, Some((f, form))) = (&inst.fields, mask_op(inst.name(), ir.wave64))
                    else {
                        for &(r, v) in &inst.writes {
                            if matches!(r, Reg::S(_)) {
                                let k = if half_write(inst, ir.wave64).is_some() { BIT } else { words.get(&v).map_or(BIT, |&w| of_word(w)) };
                                grow(&mut kinds, v, k);
                            }
                        }
                        continue;
                    };
                    let exec = Operand::Scalar { code: EXEC, dwords: 1 };
                    let second = if form.is_empty() { src.get(1).copied() } else { Some(exec) };
                    let Some(a) = src.first().map(&mut kind) else { continue };
                    let c = second.as_ref().map_or(0, &mut kind);
                    let was = kind(&exec);
                    // The result: EXEC for the forms that write it, the destination otherwise.
                    let into = if form.is_empty() { dst.as_ref().and_then(code_of) } else { Some(EXEC) };
                    let Some(value) = into.and_then(|c| inst.write(Reg::S(c))) else { continue };
                    let high = into.filter(|_| ir.wave64).and_then(|c| inst.write(Reg::S(c + 1)));
                    let mask = if ir.wave64 && high.is_none() { None } else { st.mask_bits(value, high) };
                    // The emitter keeps the source as the new EXEC, which is it where the source is on
                    // in no lane that EXEC has off.
                    let saved = form == "save" && {
                        let source = match src[0] {
                            Operand::Const(193) => Some(Bool::TRUE),
                            Operand::Const(128) => Some(Bool::FALSE),
                            ref op => code_of(op).and_then(|c| {
                                let high = inst.read(Reg::S(c + 1)).filter(|_| ir.wave64);
                                st.mask_bits(inst.read(Reg::S(c))?, high)
                            }),
                        };
                        a & WORD != 0 || source != mask
                    };
                    let to_exec = into == Some(EXEC) && f == "mov" && a & WORD != 0;
                    let k = if (to_exec || saved || form != "save" && wrong(f, a, c)) && mask.is_some() {
                        if let Some(m) = mask {
                            fix.insert(value, m);
                            if quad_on && st.bools.support(m).iter().any(|at| matches!(at, Atom::Quad(_))) {
                                let a_ok = const_mask_u64(&src[0], ir.wave64).is_some() || a & WORD == 0;
                                let c_ok = second.as_ref().is_none_or(|op| {
                                    const_mask_u64(op, ir.wave64).is_some() || c & WORD == 0
                                });
                                if f == "wqm" {
                                    quad_bad.insert(value);
                                    quad_skip.insert(value, "wqm");
                                } else if f == "cselect" {
                                    quad_bad.insert(value);
                                    quad_skip.insert(value, "cselect");
                                } else if !a_ok {
                                    quad_bad.insert(value);
                                    quad_skip.insert(value, "word_src0");
                                } else if !c_ok {
                                    quad_bad.insert(value);
                                    quad_skip.insert(value, "word_src1");
                                } else {
                                    quad_fix.insert(value);
                                }
                            }
                        }
                        BIT
                    } else {
                        match f {
                            "and" if a == BIT || c == BIT => (a | c) & (BIT | WORD),
                            _ if form == "save" => a,
                            "mov" | "wqm" => a,
                            _ => a | c,
                        }
                    };
                    grow(&mut kinds, value, k);
                    if let Some(d) = dst.as_ref().and_then(code_of).filter(|_| !form.is_empty()).and_then(|c| inst.write(Reg::S(c))) {
                        grow(&mut kinds, d, if form == "save" { was } else { k });
                    }
                }
            }
            if halves {
                // A half write leaves 0 or 1 in both dwords, the one it does not name included.
                for inst in insts() {
                    if let Some(v) = inst.write(Reg::S(EXEC)) {
                        grow(&mut kinds, v, BIT);
                    }
                }
            }
            if !changed {
                quad_fix.retain(|v| !quad_bad.contains(v));
                let seen = observed(ir, st, &fix, &quad_fix);
                fix.retain(|v, _| seen.contains(v));
                quad_fix.retain(|v| seen.contains(v));
                quad_skip.retain(|v, _| seen.contains(v));
                for &v in &quad_bad {
                    if seen.contains(&v) {
                        quad_skip.entry(v).or_insert("quad_bad");
                    }
                }
                let halves = insts()
                    .filter(|i| half_write(i, ir.wave64).is_some())
                    .flat_map(|i| i.writes.iter().map(|w| w.1))
                    .filter(|v| seen.contains(v))
                    .collect();
                return Self { halves, fix, quad_fix, quad_skip };
            }
        }
    }
}

#[cfg(test)]
impl LaneBits {
    /// How many instructions get a bit of their own, and half writes of EXEC.
    pub(crate) fn census(&self) -> (usize, usize) {
        (self.fix.len(), self.halves.len())
    }

    /// `(quad_fix_count, quad_skips)` where each skip is `(value, reason)`.
    pub(crate) fn quad_census(&self) -> (usize, Vec<(Value, &'static str)>) {
        let mut skips: Vec<_> = self.quad_skip.iter().map(|(&v, &why)| (v, why)).collect();
        skips.sort_by_key(|&(v, _)| v);
        (self.quad_fix.len(), skips)
    }

    pub(crate) fn is_fixed(&self, v: Value) -> bool {
        self.fix.contains_key(&v)
    }
}

impl Emitter<'_> {
    fn operand_lane_bit(&mut self, b: &mut Builder, inst: &Inst, op: Operand) -> Option<Id> {
        if let Some(mask) = const_mask_u64(&op, self.ir.wave64) {
            return self.atom(b, Atom::Constant(mask));
        }
        let code = code_of(&op)?;
        let word = self.load_reg_i32(b, Reg::S(code));
        let zero = b.constant_i32(0);
        let _ = inst;
        Some(b.inotequal(self.types.bool_, word, zero))
    }

    fn store_mask_bit(&mut self, b: &mut Builder, inst: &Inst, code: u8, bit: Id) {
        let mut codes = vec![code];
        // `_wrexec` leaves the same mask in its destination.
        if let (Fields::Sop { dst: Some(dst), .. }, true) = (&inst.fields, inst.name().contains("_wrexec")) {
            codes.extend(code_of(dst));
        }
        for code in codes {
            self.store_bit(b, Reg::S(code), bit);
            if self.ir.wave64 {
                self.store_bit(b, Reg::S(code + 1), bit);
            }
        }
    }

    /// Before an instruction: EXEC's bit in this lane after an `s_mov_b32` of one half of it,
    /// or operand-derived bits for `quad_fix` mask writes before their destination is overwritten.
    pub(super) fn lane_bits_before(&mut self, b: &mut Builder, inst: &Inst) -> Option<Before> {
        if let Some(high) = half_write(inst, self.ir.wave64) {
            if !inst.writes.iter().any(|w| self.lane_bits.halves.contains(&w.1)) {
                return None;
            }
            let Fields::Sop { src, .. } = &inst.fields else { return None };
            let bool_ = self.types.bool_;
            let zero = b.constant_i32(0);
            let shift = if high { 32 } else { 0 };
            let half = self.atom(b, Atom::Constant(0xFFFF_FFFF << shift))?;
            let word = inst.write(Reg::S(EXEC + u8::from(high))).and_then(|v| self.literal_words.get(&v).copied());
            let new = match word {
                Some(word) => self.atom(b, Atom::Constant(u64::from(word) << shift))?,
                None => {
                    let word = self.scalar_operand(b, inst, *src.first()?);
                    b.inotequal(bool_, word, zero)
                }
            };
            let old = self.load_reg_i32(b, Reg::S(EXEC));
            let old = b.inotequal(bool_, old, zero);
            return Some(Before::Half(b.select(bool_, half, new, old)));
        }
        if self.lane_bits.quad_fix.is_empty() {
            return None;
        }
        let targets: Vec<Reg> =
            inst.writes.iter().filter(|w| self.lane_bits.quad_fix.contains(&w.1)).map(|w| w.0).collect();
        if targets.is_empty() {
            return None;
        }
        let (Fields::Sop { src, .. }, Some((f, form))) = (&inst.fields, mask_op(inst.name(), self.ir.wave64))
        else {
            return None;
        };
        let exec = Operand::Scalar { code: EXEC, dwords: 1 };
        let second = if form.is_empty() { src.get(1).copied() } else { Some(exec) };
        let a = self.operand_lane_bit(b, inst, *src.first()?)?;
        let c = match second {
            Some(op) => Some(self.operand_lane_bit(b, inst, op)?),
            None => None,
        };
        let bit = quad_bit_op(b, self.types.bool_, f, a, c)?;
        Some(Before::QuadFix(targets.into_iter().map(|r| (r, bit)).collect()))
    }

    /// After an instruction: the lane's bit where the word it wrote is none.
    pub(super) fn lane_bits_after(&mut self, b: &mut Builder, inst: &Inst, before: Option<Before>) {
        match before {
            Some(Before::Half(bit)) => {
                self.store_bit(b, Reg::S(EXEC), bit);
                self.store_bit(b, Reg::S(EXEC + 1), bit);
                return;
            }
            Some(Before::QuadFix(entries)) => {
                for (reg, bit) in entries {
                    if let Reg::S(code) = reg {
                        self.store_mask_bit(b, inst, code, bit);
                    }
                }
                return;
            }
            None => {}
        }
        if self.lane_bits.fix.is_empty() {
            return;
        }
        let written: Vec<(Reg, Value, Bool)> =
            inst.writes.iter().filter_map(|&(r, v)| Some((r, v, *self.lane_bits.fix.get(&v)?))).collect();
        for (reg, val, mask) in written {
            let Reg::S(code) = reg else {
                bump_skip("non_sgpr");
                continue;
            };
            let Some(bit) = self.lane_bit_now(b, inst, mask) else {
                let why = if self.lane_bits.quad_fix.contains(&val) {
                    "quad_fix_none"
                } else {
                    self.lane_bits.quad_skip.get(&val).copied().unwrap_or("other")
                };
                bump_skip(why);
                continue;
            };
            self.store_mask_bit(b, inst, code, bit);
        }
    }
}
