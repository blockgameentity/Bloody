//! How many SMEM reads `VICTORY_LICM_SMEM` moves out of one loop.
//!
//! A hoisted read's value stays live across the whole loop. Unbounded, the hoist takes
//! `CS_Gather_Classified_0` (`627e7923c23cd16f`) from 168 to 255 registers and 192 bytes
//! of spill on the RTX 4090 (`VK_KHR_pipeline_executable_properties`), where the console
//! re-issued those reads each iteration exactly to keep its SGPRs free. So each loop gets
//! a budget of hoisted dwords, counting only the words the program uses (a descriptor
//! load of eight words whose tag and slot words are read costs two), and the cheapest
//! reads go first: every read moved saves one guarded call whatever its width.
//!
//! `VICTORY_LICM_SMEM=1`: [`DEFAULT_WORDS`] per loop; `=<n>` (n >= 2): `n` words;
//! `=all`: no budget.

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::parse::Instruction;

use super::licm_pressure::Types;

/// The default budget of hoisted SMEM dwords per loop.
pub(crate) const DEFAULT_WORDS: usize = 32;

/// The switch's budget, `None` when it is off (`=0` / `=off`).
pub(crate) fn budget() -> Option<usize> {
    match std::env::var("VICTORY_LICM_SMEM").ok().as_deref() {
        None | Some("" | "1") => Some(DEFAULT_WORDS),
        Some("0" | "off") => None,
        Some("all") => Some(usize::MAX),
        Some(n) => n.parse::<usize>().ok().filter(|&n| n >= 2),
    }
}

/// Who uses each id, and which `Function` variables are ever loaded.
pub(crate) struct Uses {
    users: HashMap<u32, Vec<usize>>,
    loaded: HashSet<u32>,
    /// `VICTORY_LICM_REGS=exact`: what [`Uses::words`] needs to price a value in dwords of its type.
    exact: Option<Exact>,
}

/// Result type of every id of a body, and the dwords of the module's types.
struct Exact {
    types: Types,
    result_ty: HashMap<u32, u32>,
}

impl Uses {
    pub(crate) fn of(body: &[Instruction<'_>]) -> Uses {
        let mut users: HashMap<u32, Vec<usize>> = HashMap::new();
        let mut loaded = HashSet::new();
        for (k, i) in body.iter().enumerate() {
            let o = i.operands();
            if i.op == Op::Load as u32 && o.len() >= 3 {
                loaded.insert(o[2]);
            }
            // Result-bearing instructions start `[type, result]`; their operands follow. A
            // store's operands are `[pointer, value]`. Literals land here too: harmless, they
            // only add users that are never asked about.
            let from = if i.op == Op::Store as u32 { 0 } else { 2.min(o.len()) };
            for &w in &o[from..] {
                users.entry(w).or_default().push(k);
            }
        }
        Uses { users, loaded, exact: None }
    }

    /// [`Uses::of`], priced in the dwords of each value's type when `VICTORY_LICM_REGS=exact`.
    ///
    /// `of` counts a member extracted from a call result as one dword and a value used whole as
    /// one, while the loop's own estimate ([`super::licm_pressure::live_in`]) charges a 64-bit or
    /// vector member and a whole struct their full width: on the cached `CS_ScreenProbes_*` /
    /// `CS_Gather_*` kernels that undercounts a hoist by 17-20 %, so the cap lets loops end
    /// 15-30 dwords over it. Here both sides use the same unit, and two extracts of one member
    /// cost one register, not two.
    pub(crate) fn typed(body: &[Instruction<'_>], types: &Types) -> Uses {
        let mut u = Uses::of(body);
        if exact() {
            let result_ty = body
                .iter()
                .filter(|i| super::licm::has_result(i))
                .map(|i| (i.operands()[1], i.operands()[0]))
                .collect();
            u.exact = Some(Exact { types: types.clone(), result_ty });
        }
        u
    }

    /// Whether instruction `user` of `id` is a store into a variable nobody loads.
    fn dead_store(&self, body: &[Instruction<'_>], user: usize, id: u32) -> bool {
        let (i, o) = (&body[user], body[user].operands());
        i.op == Op::Store as u32 && o.get(1) == Some(&id) && !self.loaded.contains(&o[0])
    }

    /// Whether `id` feeds anything but a store into a variable nobody loads.
    fn live(&self, body: &[Instruction<'_>], id: u32) -> bool {
        self.users.get(&id).is_some_and(|us| us.iter().any(|&u| !self.dead_store(body, u, id)))
    }

    /// The dwords of call result `r` the program uses: live `OpCompositeExtract`s of it, or 1
    /// for a value used whole (`exact`: its members' widths, once per member; its whole type).
    pub(crate) fn words(&self, body: &[Instruction<'_>], r: u32) -> usize {
        let Some(us) = self.users.get(&r) else { return 0 };
        if let Some(x) = &self.exact
            && let Some(n) = self.exact_words(body, us, r, x) {
                return n;
            }
        let mut n = 0;
        for &u in us {
            let i = &body[u];
            if i.op == Op::CompositeExtract as u32 && i.operands().get(2) == Some(&r) {
                n += usize::from(self.live(body, i.operands()[1]));
            } else {
                n = n.max(1);
            }
        }
        n
    }

    /// `None` when the type of `r` is not one the estimate prices (the plain count stands).
    fn exact_words(&self, body: &[Instruction<'_>], us: &[usize], r: u32, x: &Exact) -> Option<usize> {
        let ty = *x.result_ty.get(&r)?;
        let total = x.types.dwords(ty)?;
        let (mut members, mut whole) = (HashSet::new(), false);
        for &u in us {
            let o = body[u].operands();
            if body[u].op == Op::CompositeExtract as u32 && o.len() >= 4 && o[2] == r {
                if self.live(body, o[1]) {
                    members.insert(o[3]);
                }
            } else if !self.dead_store(body, u, r) {
                whole = true;
            }
        }
        Some(if whole { total } else { members.iter().map(|&m| x.types.member(ty, m).unwrap_or(1)).sum::<usize>().min(total) })
    }
}

/// Each loop's worst instruction under the [`peak`] limit; empty when there is none to apply.
pub(crate) struct Peaks<'a> {
    sets: &'a [HashSet<usize>],
    words: Vec<usize>,
    limit: usize,
    spare: usize,
}

impl<'a> Peaks<'a> {
    /// `sets`/`members`: the loops' blocks; `block` (the liveness of the whole body) only runs when needed.
    pub(crate) fn of<'m>(
        capped: bool,
        sets: &'a [HashSet<usize>],
        block: impl FnOnce() -> Vec<usize>,
        members: impl Iterator<Item = &'m [usize]>,
    ) -> Peaks<'a> {
        let limit = peak().filter(|_| capped && !sets.is_empty());
        let words = match limit {
            Some(_) => {
                let block = block();
                members.map(|m| m.iter().map(|&b| block[b]).max().unwrap_or(0)).collect()
            }
            None => Vec::new(),
        };
        let (limit, spare) = limit.unwrap_or((usize::MAX, 0));
        Peaks { sets, words, limit, spare }
    }

    pub(crate) fn of_loop(&self, index: usize) -> Option<usize> {
        self.words.get(index).copied()
    }

    /// `room` of the live-in cap, under the limit: what is left below it above the worst loop inside
    /// `in_loop`, and never less than the spare. A loop already past it takes its `candidates`
    /// (`(call, the calls its move needs)`, priced by `words`) only if all of them fit in the spare.
    pub(crate) fn room(
        &self,
        room: usize,
        in_loop: &HashSet<usize>,
        candidates: &[(usize, Vec<usize>)],
        words: impl Fn(usize) -> usize,
    ) -> usize {
        let worst = self.words.iter().zip(self.sets).filter(|(_, s)| s.is_subset(in_loop)).map(|(&w, _)| w).max();
        let Some(worst) = worst else { return room };
        if worst < self.limit {
            return room.min((self.limit - worst).max(self.spare));
        }
        let calls: HashSet<usize> = candidates.iter().flat_map(|c| c.1.iter().copied()).collect();
        if calls.into_iter().map(words).sum::<usize>() <= self.spare { room } else { 0 }
    }

    /// `added` dwords now stay live through `in_loop` and every loop inside it.
    pub(crate) fn add(&mut self, in_loop: &HashSet<usize>, added: usize) {
        for (w, s) in self.words.iter_mut().zip(self.sets) {
            if s.is_subset(in_loop) {
                *w += added;
            }
        }
    }
}

/// The default cap of values a hoisted loop keeps live from before it, in dwords
/// (`VICTORY_LICM_REGS`): `CS_Gather_Classified_0`'s outer loop holds 74 with the resolves
/// numbered (`VICTORY_GVN_ROOT=1`), 374 without, where the hoist alone would spill.
pub(crate) const DEFAULT_REGS: usize = 96;

/// The cap on the estimated dwords a loop reads that were defined before it, after the
/// table resolves are hoisted ([`super::licm_pressure::live_in`]); `None` = no cap
/// (`VICTORY_LICM_REGS=off`). Unset: [`DEFAULT_REGS`]; `=<n>`: `n`. `=exact` / `=exact:<n>` /
/// `=exact:off` take the same caps with the exact dword accounting ([`exact`]). `vars`: the variable-aware build of the pass.
pub(crate) fn regs(vars: bool) -> Option<usize> {
    let v = std::env::var("VICTORY_LICM_REGS").ok();
    let cap = parse_regs(v.as_deref()).0;
    // `vars` (`VICTORY_LICM_VARS`, [`super::licm_vars`]) counts the register file's dwords too, which the
    // default of 96 was not tuned for: with the cap unset, it is [`VARS_REGS`].
    let base = parse_peak(v.as_deref()).0;
    if cap == Some(DEFAULT_REGS) && base.is_none_or(|s| s.is_empty() || s == "exact") && vars {
        return Some(VARS_REGS);
    }
    cap
}

/// The cap when `VICTORY_LICM_VARS=1` counts register-file variables ([`super::licm_vars`]): on the 305 hot
/// compute programs of 1,500-9,000 native instructions 128 lowers the estimated peak of 75 and raises one
/// (-973 dwords); 96 would also unhoist `CS_Prop_BatchNoCull` (152 -> 1,822 global loads).
pub(crate) const VARS_REGS: usize = 128;

/// Whether `VICTORY_LICM_REGS=exact...` is set: a value is priced in the dwords of its type
/// ([`Uses::typed`]), statements' operands count as reads in the loop's estimate
/// ([`super::licm_pressure::live_in`]) and two extracts of one member cost one dword. Off by
/// default: the caps were tuned on the plain count, so a run that turns it on re-measures
/// register counts first. The variable is already keyed, so no key wiring is needed.
pub(crate) fn exact() -> bool {
    parse_regs(std::env::var("VICTORY_LICM_REGS").ok().as_deref()).1
}

/// The default of [`peak`]'s limit, in dwords of this estimate at the time of the hoist: the big loops of
/// `CS_GenerateShadowMasks_*` read 224-233 then (168 registers on the device).
pub(crate) const DEFAULT_PEAK: usize = 160;
/// The default of [`peak`]'s spare: the hoist a loop past the limit still takes whole. The loops of
/// `CS_Gather_*`, `298a2e62` and `5b5e531f` move 4-5 resolves (and are as full), the shadow masks 14-15.
pub(crate) const DEFAULT_SPARE: usize = 32;

/// `(limit, spare)`: a loop whose worst instruction already keeps `limit` dwords live
/// ([`super::licm_pressure::block_peaks`]) takes a hoist of at most `spare` dwords, or none of it.
/// [`regs`] only bounds what enters a loop, and on `CS_GenerateShadowMasks_*` it let 14 resolves into a
/// loop whose body was already full (estimated peak 217 -> 280 dwords, 168 registers).
/// `VICTORY_LICM_REGS=[<cap>,]peak:<limit>[/<spare>]`, `peak:off` = no limit; none either with the cap off.
pub(crate) fn peak() -> Option<(usize, usize)> {
    parse_peak(std::env::var("VICTORY_LICM_REGS").ok().as_deref()).1
}

/// A `VICTORY_LICM_REGS` value without its `peak:` part, and the peak limit it names.
fn parse_peak(v: Option<&str>) -> (Option<&str>, Option<(usize, usize)>) {
    let default = (DEFAULT_PEAK, DEFAULT_SPARE);
    let Some(v) = v else { return (None, Some(default)) };
    let (rest, peak) = match v.split_once("peak:") {
        Some((rest, peak)) => (rest.trim_end_matches(','), peak),
        None => (v, ""),
    };
    let (limit, spare) = peak.split_once('/').unwrap_or((peak, ""));
    let peak = match limit {
        "off" | "all" => None,
        n => Some((n.parse().unwrap_or(default.0), spare.parse().unwrap_or(default.1))),
    };
    (Some(rest), peak)
}

/// `(cap, exact)` of a `VICTORY_LICM_REGS` value.
fn parse_regs(v: Option<&str>) -> (Option<usize>, bool) {
    let v = parse_peak(v).0;
    let (exact, cap) = match v {
        Some("exact") => (true, ""),
        Some(s) if s.starts_with("exact:") => (true, &s["exact:".len()..]),
        Some(s) => (false, s),
        None => (false, ""),
    };
    let cap = match cap {
        "" => Some(DEFAULT_REGS),
        "off" | "all" => None,
        n => n.parse::<usize>().ok().or(Some(DEFAULT_REGS)),
    };
    (cap, exact)
}

/// `VICTORY_LICM_MIN_SITES=<n>` (`=0`/`=1` = every invariant resolve is a candidate): a table resolve
/// class leaves a loop only when its in-loop sites weigh at least `n` ([`site_weight`]). One resolve
/// in one conditional block runs once per taken trip; hoisted it runs once per loop entry and its
/// 4-5 dwords stay live across the whole loop, which on `CS_GenerateShadowMasks_*` is 13 resolved views.
pub(crate) fn min_sites() -> usize {
    std::env::var("VICTORY_LICM_MIN_SITES").ok().and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_MIN_SITES)
}

/// Default of [`min_sites`].
pub(crate) const DEFAULT_MIN_SITES: usize = 0;

/// What one in-loop resolve site weighs: four in a block every iteration runs, one in a conditional block.
///
/// Nesting depth is not counted: a class left alone because it is rarely run must stay alone in the
/// next round too, when the loop around this one is the one hoisted from (the first try weighted a
/// site eight times per loop inside, and the classes it left moved out of the outer loop instead:
/// 43 fewer loads in `CS_GenerateShadowMasks_Checkerboard_NoHair`, live-in +5 dwords).
pub(crate) fn site_weight(dominates_latches: bool) -> usize {
    if dominates_latches { 4 } else { 1 }
}

/// The SMEM calls (body indices) one loop may move: each candidate is `(its own index, the
/// SMEM calls its move needs, itself included)`; the cheapest go first while the words fit.
pub(crate) fn pick(mut candidates: Vec<(usize, Vec<usize>)>, words: impl Fn(usize) -> usize, budget: usize) -> HashSet<usize> {
    let cost = |c: &Vec<usize>| c.iter().map(|&k| words(k)).sum::<usize>();
    candidates.sort_by_key(|(k, c)| (cost(c), *k));
    let mut chosen: HashSet<usize> = HashSet::new();
    let mut used = 0usize;
    for (_, needs) in candidates {
        let extra: usize = needs.iter().filter(|k| !chosen.contains(k)).map(|&k| words(k)).sum();
        if used.saturating_add(extra) <= budget {
            used += extra;
            chosen.extend(needs);
        }
    }
    chosen
}

#[cfg(test)]
mod tests {
    use victory_spirv::enums::{StorageClass, function_control};
    use victory_spirv::module::Module;
    use victory_spirv::parse::parse;

    use super::*;

    #[test]
    fn regs_values_keep_their_old_meaning_and_exact_rides_on_them() {
        let cases: [(Option<&str>, Option<usize>, bool); 11] = [
            (None, Some(DEFAULT_REGS), false),
            (Some(""), Some(DEFAULT_REGS), false),
            (Some("off"), None, false),
            (Some("all"), None, false),
            (Some("40"), Some(40), false),
            (Some("nonsense"), Some(DEFAULT_REGS), false),
            (Some("exact"), Some(DEFAULT_REGS), true),
            (Some("exact:64"), Some(64), true),
            (Some("exact:off"), None, true),
            (Some("exact:"), Some(DEFAULT_REGS), true),
            (Some("exactly"), Some(DEFAULT_REGS), false),
        ];
        for (value, cap, exact) in cases {
            assert_eq!(parse_regs(value), (cap, exact), "VICTORY_LICM_REGS={value:?}");
        }
    }

    #[test]
    fn the_peak_part_is_split_off_the_cap() {
        let default = Some((DEFAULT_PEAK, DEFAULT_SPARE));
        #[allow(clippy::type_complexity)] let cases: [(Option<&str>, Option<&str>, Option<(usize, usize)>); 7] = [
            (None, None, default),
            (Some("40"), Some("40"), default),
            (Some("40,peak:200"), Some("40"), Some((200, DEFAULT_SPARE))),
            (Some("peak:200/8"), Some(""), Some((200, 8))),
            (Some("peak:off"), Some(""), None),
            (Some("exact:64,peak:90"), Some("exact:64"), Some((90, DEFAULT_SPARE))),
            (Some("off,peak:nonsense"), Some("off"), default),
        ];
        for (value, rest, peak) in cases {
            assert_eq!(parse_peak(value), (rest, peak), "VICTORY_LICM_REGS={value:?}");
        }
        assert_eq!(parse_regs(Some("peak:90")), (Some(DEFAULT_REGS), false));
        assert_eq!(parse_regs(Some("40,peak:90")), (Some(40), false));
    }

    /// One call result per case, each followed by what the program does with it.
    struct Fixture {
        bytes: Vec<u8>,
        /// `[member 1 (a 64-bit word) extracted once, member 0 extracted twice, only a dead
        /// member extracted, a uvec4 used whole, a struct used whole and extracted]`.
        results: [u32; 5],
    }

    fn fixture() -> Fixture {
        let mut m = Module::new();
        let (void, u32_, u64_, uvec4, strukt, ptr, fn_main, main, helper) =
            (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
        m.op(Op::TypeVoid, None, Some(void), &[]);
        m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
        m.op(Op::TypeInt, None, Some(u64_), &[64, 0]);
        m.op(Op::TypeVector, None, Some(uvec4), &[u32_.0, 4]);
        m.op(Op::TypeStruct, None, Some(strukt), &[u32_.0, u64_.0, u32_.0]);
        m.op(Op::TypePointer, None, Some(ptr), &[StorageClass::Function as u32, u32_.0]);
        m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);
        m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
        let entry = m.id();
        m.op(Op::Label, None, Some(entry), &[]);
        let (kept, sink) = (m.id(), m.id());
        for v in [kept, sink] {
            m.op_in_function(Op::Variable, Some(ptr), Some(v), &[StorageClass::Function as u32]);
        }
        let results = [m.id(), m.id(), m.id(), m.id(), m.id()];
        let tys = [strukt, strukt, strukt, uvec4, strukt];
        for (r, ty) in results.iter().zip(tys) {
            m.op(Op::FunctionCall, Some(ty), Some(*r), &[helper.0]);
        }
        let extract = |m: &mut Module, ty, r: victory_spirv::Id, member: u32, to: victory_spirv::Id| {
            let e = m.id();
            m.op(Op::CompositeExtract, Some(ty), Some(e), &[r.0, member]);
            m.op(Op::Store, None, None, &[to.0, e.0]);
        };
        extract(&mut m, u64_, results[0], 1, kept);
        extract(&mut m, u32_, results[1], 0, kept);
        extract(&mut m, u32_, results[1], 0, kept);
        extract(&mut m, u32_, results[2], 2, sink);
        extract(&mut m, u32_, results[4], 0, kept);
        let (whole, whole_too) = (m.id(), m.id());
        m.op(Op::FunctionCall, Some(u32_), Some(whole), &[helper.0, results[3].0]);
        m.op(Op::FunctionCall, Some(u32_), Some(whole_too), &[helper.0, results[4].0]);
        let loaded = m.id();
        m.op(Op::Load, Some(u32_), Some(loaded), &[kept.0]);
        m.op(Op::Return, None, None, &[]);
        m.op(Op::FunctionEnd, None, None, &[]);
        Fixture { bytes: m.finish(), results: results.map(|r| r.0) }
    }

    fn words(exact: bool) -> [usize; 5] {
        let f = fixture();
        let all = parse(&f.bytes).expect("parses");
        let start = all.iter().position(|i| i.op == Op::Function as u32).expect("function");
        let stop = all.iter().position(|i| i.op == Op::FunctionEnd as u32).expect("end");
        let body = &all[start + 1..stop];
        let types = Types::of(&all);
        let mut uses = Uses::of(body);
        if exact {
            let result_ty = body
                .iter()
                .filter(|i| super::super::licm::has_result(i))
                .map(|i| (i.operands()[1], i.operands()[0]))
                .collect();
            uses.exact = Some(Exact { types, result_ty });
        }
        f.results.map(|r| uses.words(body, r))
    }

    #[test]
    fn the_plain_count_is_one_dword_per_extract_or_whole_use() {
        assert_eq!(words(false), [1, 2, 0, 1, 1], "a 64-bit member, a duplicate extract and a vector all cost what they cost");
    }

    #[test]
    fn the_exact_count_prices_members_and_types_and_merges_duplicates() {
        // 64-bit member = 2; member 0 twice = 1; a dead extract = 0; uvec4 whole = 4;
        // struct {u32, u64, u32} used whole (and extracted) = 4.
        assert_eq!(words(true), [2, 1, 0, 4, 4]);
    }

    #[test]
    fn typed_is_the_plain_count_unless_the_switch_is_exact() {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::remove_var("VICTORY_LICM_REGS") };
        let f = fixture();
        let all = parse(&f.bytes).expect("parses");
        let body = &all[all.iter().position(|i| i.op == Op::Function as u32).expect("function") + 1..];
        assert!(Uses::typed(body, &Types::of(&all)).exact.is_none());
        // SAFETY: as above.
        unsafe { std::env::set_var("VICTORY_LICM_REGS", "exact:64") };
        assert!(Uses::typed(body, &Types::of(&all)).exact.is_some());
        assert_eq!((regs(false), exact()), (Some(64), true));
    }
}
