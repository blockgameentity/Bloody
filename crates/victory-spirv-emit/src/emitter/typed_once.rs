//! `VICTORY_TYPED_ONCE=1` (off by default; keyed; needs `VICTORY_TYPED_OUTLINE`): a typed load's format is decoded once
//! per descriptor instead of at every load.
//!
//! `VICTORY_GVN_FORMAT` and the loop hoist already read the 7-bit format *code* once per descriptor, but every
//! `typed_ld` call still turns it into field widths, offsets, divisors and kind predicates (~40 selects and compares).
//! Those depend on the code alone. With the switch the emitter also writes, for each `typed_ld` it used:
//!
//! * `typed_fmt_once(code) -> (word, den0, den2, den3)`: the packed layout ([`WIDTH0`]..[`INT`]) and the divisor bits of
//!   channels 0/1, 2 and 3;
//! * `typed_ld_once(base, offset, [len], word, den...)`: `typed_ld` with the same view alignment, bounded loads and
//!   conversions ([`Emitter::typed_decode_channels`] is shared), its tables replaced by the decoded words.
//!
//! [`apply`] runs after the hoists. It groups the entry function's `typed_ld` calls by the descriptor read their code
//! comes from, puts one `typed_fmt_once` call right after that read and points the group's loads at `typed_ld_once`.
//! A group is taken when a load sits in a loop the read is outside of, or when the read is in no loop and two or more
//! loads share it. A descriptor read again inside the loop (it may change there), and a code that is not a plain
//! descriptor read (a phi, a select), keep `typed_ld`. Helpers nothing calls are removed again.
//!
//! The decode is pure arithmetic on a value that already exists there, so running it for a code 0 view (whose loads take
//! the plain arm) has no effect. It costs live registers: two dwords per descriptor for x/xy loads, up to four for xyzw,
//! so at most [`MAX_DESCRIPTORS`] groups are taken, those with most in-loop loads first.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;
use victory_spirv::opt::defined_id_index;
use victory_spirv::parse::{Instruction, parse};

use super::Emitter;
use super::gvn::Roles;
use super::typed_format_conv::{Parts, SINT, SNORM, UINT, UNORM};

const OP_NAME: u32 = 5;
const OP_MEMBER_NAME: u32 = 6;
const OP_ENTRY_POINT: u32 = 15;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COPY_OBJECT: u32 = 83;
const OP_LOOP_MERGE: u32 = 246;
const OP_LABEL: u32 = 248;
const OP_DECORATE_ID: u32 = 332;

/// Bit positions of the decoded word. Bits 0..4 are the code's own low nibble (channel count - 1, class), so
/// [`Emitter::element_is8`] reads the word as it reads a code; the 5-bit fields follow.
pub(super) const WIDTH0: u32 = 4;
pub(super) const OFF2: u32 = 9;
pub(super) const WIDTH2: u32 = 14;
pub(super) const OFF3: u32 = 19;
pub(super) const WIDTH3: u32 = 24;
/// Predicates of the kind: UNORM or UINT, UNORM or SNORM, UINT or SINT.
pub(super) const UNSIGNED: u32 = 1 << 29;
pub(super) const NORM: u32 = 1 << 30;
pub(super) const INT: u32 = 1 << 31;

/// `(width of x and y, offset and width of z, offset and width of w)` by class, as `typed_decode_channels` selects
/// them. The last class has no w; the entry is what that function reads for an unknown code that claims one.
const LAYOUT: [(u32, u32, u32, u32, u32); 4] =
    [(8, 16, 8, 24, 8), (16, 0, 16, 16, 16), (10, 20, 10, 30, 2), (11, 22, 10, 30, 2)];
/// `(UNORM, every other kind)` divisors by class: channels 0/1, 2 and 3.
const DIVISORS: [([f32; 4], [f32; 4]); 3] = [
    ([255.0, 65535.0, 1023.0, 2047.0], [127.0, 32767.0, 511.0, 1023.0]),
    ([255.0, 65535.0, 1023.0, 1023.0], [127.0, 32767.0, 511.0, 511.0]),
    ([255.0, 65535.0, 3.0, 3.0], [127.0, 32767.0, 1.0, 1.0]),
];

/// Most descriptors one module keeps decoded.
const MAX_DESCRIPTORS: usize = 16;

thread_local! {
    static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
    static EVERY_SITE: Cell<bool> = const { Cell::new(false) };
}

/// Tests turn the switch without touching the process environment.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCE.with(|f| f.set(on));
}

/// Tests take a descriptor's lone load outside every loop too, to compare the two helpers on one access.
#[cfg(test)]
pub(crate) fn force_every_site(on: bool) {
    EVERY_SITE.with(|f| f.set(on));
}

/// Whether the emitter writes the decode-once helpers. `VICTORY_TYPED_BRANCH` has its own load body and keeps it.
pub(super) fn wanted() -> bool {
    FORCE.with(Cell::get).unwrap_or_else(|| std::env::var_os("VICTORY_TYPED_ONCE").is_some_and(|v| v == "1"))
        && super::typed_format_outline::enabled()
        && !super::typed_format_branch::enabled()
}

/// A format decoded ahead of the load: the packed word and the divisors (`f32`) of channels 0/1, 2 and 3. A divisor
/// of a channel the load does not name repeats an earlier one and is never read.
#[derive(Clone, Copy)]
pub(super) struct Once {
    pub word: Id,
    pub den: [Id; 3],
}

/// Divisors a load of `n` channels takes.
fn divisors(n: usize) -> usize {
    n.max(2) - 1
}

/// The helper ids [`apply`] needs ([`Roles::typed_once`]).
#[derive(Clone, Debug, Default)]
pub(crate) struct Helpers {
    pub fmt: Option<u32>,
    /// `(typed_ld, typed_ld_once, divisors)`.
    pub loads: Vec<(u32, u32, usize)>,
}

impl Helpers {
    pub(crate) fn of(h: &super::memory_guard::HelperFns) -> Self {
        let loads = (0..16)
            .filter_map(|k| Some((h.typed_ld[k]?.0, h.typed_ld_once[k]?.0, divisors(k % 4 + 1))))
            .collect();
        Helpers { fmt: h.typed_fmt_once.map(|i| i.0), loads }
    }
}

impl Emitter<'_> {
    /// Reserves the decode-once twin of `typed_ld[k]`.
    pub(super) fn want_typed_once(&mut self, b: &mut Builder, k: usize) {
        if wanted() {
            let _ = self.helpers.typed_ld_once[k].get_or_insert_with(|| b.id());
            let _ = self.helpers.typed_fmt_once.get_or_insert_with(|| b.id());
        }
    }

    /// A 5-bit field of the decoded word.
    pub(super) fn once_field(&mut self, b: &mut Builder, word: Id, at: u32) -> Id {
        let u32_ = self.types.u32_;
        let (sh, mask) = (b.constant_u32(at), b.constant_u32(31));
        let v = b.shift_right_logical(u32_, word, sh);
        b.bitwise_and(u32_, v, mask)
    }

    /// A predicate bit of the decoded word.
    pub(super) fn once_flag(&mut self, b: &mut Builder, word: Id, bit: u32) -> Id {
        let (mask, zero) = (b.constant_u32(bit), b.constant_u32(0));
        let v = b.bitwise_and(self.types.u32_, word, mask);
        b.inotequal(self.types.bool_, v, zero)
    }

    /// The helpers' bodies; runs with the other typed helpers, before the guarded loads they call.
    pub(super) fn emit_typed_once_fns(&mut self, b: &mut Builder) {
        for k in 0..16 {
            if let Some(id) = self.helpers.typed_ld_once[k] {
                self.emit_typed_ld_once_fn(b, id, k >= 8, k % 8 >= 4, k % 4 + 1);
            }
        }
        if let Some(id) = self.helpers.typed_fmt_once {
            self.emit_typed_fmt_once_fn(b, id);
        }
    }

    fn emit_typed_ld_once_fn(&mut self, b: &mut Builder, fn_id: Id, bounded: bool, d16: bool, n: usize) {
        let (u32_, f32_, u32_4) = (self.types.u32_, self.types.f32_, self.types.u32_4);
        let count = divisors(n);
        let (function, params) = self.open_typed_fn(b, fn_id, "typed_ld_once", u32_4, bounded, count);
        let word = params[params.len() - 1 - count];
        let dens: Vec<Id> = params[params.len() - count..].iter().map(|&d| b.bitcast(f32_, d)).collect();
        let den = [0, 1, 2].map(|k: usize| dens[k.min(count - 1)]);
        let (base, off) = self.helper_view(b, params[0], params[1]);
        let (one, two, three) = (b.constant_u32(1), b.constant_u32(2), b.constant_u32(3));
        let low = b.bitwise_and(u32_, word, three);
        let cnt = b.iadd(u32_, low, one);
        let cls = b.shift_right_logical(u32_, word, two);
        let cls = b.bitwise_and(u32_, cls, three);
        // The kind is spent: its predicates are bits of the word.
        let p = Parts { code: word, cnt, cls, kind: word, once: Some(Once { word, den }) };
        let (aligned, shift) = self.dword_field(b, off);
        let w = self.typed_words(b, base, aligned, shift, word, n);
        let vec = self.typed_ld_generic(b, p, w, n, d16);
        b.return_value(vec);
        b.end_function(function);
        self.view_bound = None;
    }

    fn emit_typed_fmt_once_fn(&mut self, b: &mut Builder, fn_id: Id) {
        let (u32_, u32_4) = (self.types.u32_, self.types.u32_4);
        let (function, params) = b.function_with_params_at(fn_id, "typed_fmt_once", u32_4, &[u32_], self.helper_control());
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let p = self.format_parts(b, params[0]);
        let fifteen = b.constant_u32(15);
        let nibble = b.bitwise_and(u32_, p.code, fifteen);
        let packed = LAYOUT.map(|(w0, o2, w2, o3, w3)| w0 << WIDTH0 | o2 << OFF2 | w2 << WIDTH2 | o3 << OFF3 | w3 << WIDTH3);
        let layout = self.by_class(b, p.cls, packed);
        let mut flags = b.constant_u32(0);
        for (kind, bits) in [(SINT, INT), (UINT, UNSIGNED | INT), (SNORM, NORM), (UNORM, UNSIGNED | NORM)] {
            let is = self.is_kind(b, p.kind, kind);
            let bits = b.constant_u32(bits);
            flags = b.select(u32_, is, bits, flags);
        }
        let word = b.bitwise_or(u32_, nibble, layout);
        let word = b.bitwise_or(u32_, word, flags);
        let is_unorm = self.is_kind(b, p.kind, UNORM);
        let mut out = vec![word];
        for (unorm, other) in DIVISORS {
            let unorm = self.by_class(b, p.cls, unorm.map(f32::to_bits));
            let other = self.by_class(b, p.cls, other.map(f32::to_bits));
            out.push(b.select(u32_, is_unorm, unorm, other));
        }
        let vec = b.composite_construct(u32_4, &out);
        b.return_value(vec);
        b.end_function(function);
    }
}

/// Points the loads of loop- or program-constant descriptors at the decoded helpers (module docs).
pub(crate) fn apply(spirv: &mut Vec<u8>, roles: &Roles) {
    if roles.typed_once.loads.is_empty() {
        return;
    }
    if let Some((out, taken)) = run(spirv, roles) {
        if taken > 0 {
            tracing::debug!(descriptors = taken, "typed formats decoded once");
        }
        *spirv = out;
    }
}

/// Where a format code comes from: the body index of the descriptor read, and the field of its result.
type Source = (usize, Option<u32>);

/// One `typed_ld` call on a known descriptor.
struct Site {
    at: usize,
    /// In a loop that does not hold the descriptor read.
    hoisted: bool,
    /// The call's result type (`v4u32`), the code's type (`u32`) and the divisors the load takes.
    vec: u32,
    word: u32,
    divisors: usize,
}

/// The rewritten module and how many descriptors it decodes ahead; `None` for a module this pass does not understand.
pub(crate) fn run(spirv: &[u8], roles: &Roles) -> Option<(Vec<u8>, usize)> {
    let helpers = &roles.typed_once;
    let fmt = helpers.fmt?;
    let all = parse(spirv)?;
    let main = all.iter().find(|i| i.op == OP_ENTRY_POINT)?.operands()[1];
    let start = all.iter().position(|i| i.op == OP_FUNCTION && i.operands()[1] == main)?;
    let stop = start + all[start..].iter().position(|i| i.op == OP_FUNCTION_END)?;

    let mut labels: HashMap<u32, usize> = HashMap::new();
    let mut def: HashMap<u32, usize> = HashMap::new();
    for (i, ins) in all.iter().enumerate().take(stop).skip(start) {
        match ins.op {
            OP_LABEL => {
                labels.insert(ins.operands()[0], i);
            }
            OP_FUNCTION_CALL | OP_COMPOSITE_EXTRACT | OP_COPY_OBJECT => {
                def.insert(ins.operands()[1], i);
            }
            _ => {}
        }
    }
    // Loops as `[header, merge)` spans. A span only decides what is worth taking: the decode sits right after the
    // descriptor read, which dominates every use of the code whatever the blocks' order.
    let mut loops: Vec<(usize, usize)> = Vec::new();
    let mut header = start;
    for (i, ins) in all.iter().enumerate().take(stop).skip(start) {
        if ins.op == OP_LABEL {
            header = i;
        } else if ins.op == OP_LOOP_MERGE {
            loops.push((header, labels.get(&ins.operands()[0]).copied().filter(|&m| m > i).unwrap_or(stop)));
        }
    }
    let holds = |l: &(usize, usize), i: usize| (l.0..l.1).contains(&i);

    let copied = |mut id: u32| {
        while let Some(&k) = def.get(&id).filter(|&&k| all[k].op == OP_COPY_OBJECT) {
            id = all[k].operands()[2];
        }
        id
    };
    let source = |code: u32| -> Option<Source> {
        let k = *def.get(&copied(code))?;
        let o = all[k].operands();
        if all[k].op == OP_FUNCTION_CALL {
            return roles.format_word.contains(&o[2]).then_some((k, None));
        }
        let &[_, _, composite, field] = o else { return None };
        let c = *def.get(&copied(composite))?;
        (all[c].op == OP_FUNCTION_CALL && roles.format_extracts.contains(&(all[c].operands()[2], field)))
            .then_some((c, Some(field)))
    };

    let mut groups: BTreeMap<Source, Vec<Site>> = BTreeMap::new();
    for (at, ins) in all.iter().enumerate().take(stop).skip(start) {
        let o = ins.operands();
        if ins.op != OP_FUNCTION_CALL {
            continue;
        }
        let Some(&(_, _, divisors)) = helpers.loads.iter().find(|l| l.0 == o[2]) else { continue };
        let code = *o.last()?;
        let Some(from) = source(code) else { continue };
        let hoisted = loops.iter().any(|l| holds(l, at) && !holds(l, from.0));
        let word = all[*def.get(&code)?].operands()[0];
        groups.entry(from).or_default().push(Site { at, hoisted, vec: o[0], word, divisors });
    }
    let every = EVERY_SITE.with(Cell::get);
    let mut taken: Vec<(Source, Vec<Site>)> = groups
        .into_iter()
        .filter(|(from, sites)| {
            let in_loop = loops.iter().any(|l| holds(l, from.0));
            every || sites.iter().any(|s| s.hoisted) || (!in_loop && sites.len() > 1)
        })
        .collect();
    taken.sort_by_key(|(from, sites)| (std::cmp::Reverse((sites.iter().filter(|s| s.hoisted).count(), sites.len())), *from));
    taken.truncate(MAX_DESCRIPTORS);

    let mut bound = u32::from_le_bytes(spirv[12..16].try_into().ok()?);
    let mut fresh = || {
        bound += 1;
        bound - 1
    };
    // New instructions after a body index, and the calls to replace.
    let mut after: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut replaced: HashMap<usize, Vec<u32>> = HashMap::new();
    for ((from, field), sites) in &taken {
        let new = after.entry(*from).or_default();
        let (vec, u32_) = (sites[0].vec, sites[0].word);
        let result = all[*from].operands()[1];
        let code = match field {
            None => result,
            Some(field) => {
                let id = fresh();
                new.push(vec![OP_COMPOSITE_EXTRACT, u32_, id, result, *field]);
                id
            }
        };
        let decoded = fresh();
        new.push(vec![OP_FUNCTION_CALL, vec, decoded, fmt, code]);
        let parts: Vec<u32> = (0..=sites.iter().map(|s| s.divisors).max()? as u32)
            .map(|k| {
                let id = fresh();
                new.push(vec![OP_COMPOSITE_EXTRACT, u32_, id, decoded, k]);
                id
            })
            .collect();
        for s in sites {
            let o = all[s.at].operands();
            let once = helpers.loads.iter().find(|l| l.0 == o[2])?.1;
            let mut call = vec![OP_FUNCTION_CALL, o[0], o[1], once];
            call.extend_from_slice(&o[3..o.len() - 1]);
            call.extend_from_slice(&parts[..=s.divisors]);
            replaced.insert(s.at, call);
        }
    }

    // The helpers nothing calls now, with the names and decorations of what they define.
    let mut called: HashSet<u32> = replaced.values().map(|c| c[3]).collect();
    called.extend((!taken.is_empty()).then_some(fmt));
    called.extend(
        all.iter().enumerate().filter(|(i, ins)| ins.op == OP_FUNCTION_CALL && !replaced.contains_key(i)).map(|(_, ins)| ins.operands()[2]),
    );
    let ours = |f: u32| f == fmt || helpers.loads.iter().any(|l| l.0 == f || l.1 == f);
    let mut gone = vec![false; all.len()];
    let mut dead_ids: HashSet<u32> = HashSet::new();
    let mut dropping = false;
    for (i, ins) in all.iter().enumerate() {
        if ins.op == OP_FUNCTION {
            let f = ins.operands()[1];
            dropping = ours(f) && !called.contains(&f);
        }
        if dropping {
            gone[i] = true;
            if let Some(k) = defined_id_index(ins.op as u16)? {
                dead_ids.insert(ins.operands()[k]);
            }
        }
        if ins.op == OP_FUNCTION_END {
            dropping = false;
        }
    }
    let annotates_dead = |ins: &Instruction<'_>| {
        matches!(ins.op, OP_NAME | OP_MEMBER_NAME | OP_DECORATE | OP_MEMBER_DECORATE | OP_DECORATE_ID)
            && dead_ids.contains(&ins.operands()[0])
    };

    let mut out: Vec<u8> = Vec::with_capacity(spirv.len());
    out.extend_from_slice(&spirv[..20]);
    out[12..16].copy_from_slice(&bound.to_le_bytes());
    let put = |out: &mut Vec<u8>, op: u32, ops: &[u32]| {
        out.extend_from_slice(&((ops.len() as u32 + 1) << 16 | op).to_le_bytes());
        out.extend(ops.iter().flat_map(|w| w.to_le_bytes()));
    };
    for (i, ins) in all.iter().enumerate() {
        if gone[i] || annotates_dead(ins) {
            continue;
        }
        match replaced.get(&i) {
            Some(call) => put(&mut out, call[0], &call[1..]),
            None => put(&mut out, ins.op, ins.operands()),
        }
        for new in after.get(&i).into_iter().flatten() {
            put(&mut out, new[0], &new[1..]);
        }
    }
    Some((out, taken.len()))
}
