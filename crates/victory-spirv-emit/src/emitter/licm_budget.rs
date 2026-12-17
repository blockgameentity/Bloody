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
        Uses { users, loaded }
    }

    /// Whether `id` feeds anything but a store into a variable nobody loads.
    fn live(&self, body: &[Instruction<'_>], id: u32) -> bool {
        self.users.get(&id).is_some_and(|us| {
            us.iter().any(|&u| {
                let o = body[u].operands();
                !(body[u].op == Op::Store as u32 && o.get(1) == Some(&id) && !self.loaded.contains(&o[0]))
            })
        })
    }

    /// The dwords of call result `r` the program uses: live `OpCompositeExtract`s of it, or 1
    /// for a value used whole.
    pub(crate) fn words(&self, body: &[Instruction<'_>], r: u32) -> usize {
        let Some(us) = self.users.get(&r) else { return 0 };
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
}

/// The default cap of values a hoisted loop keeps live from before it, in dwords
/// (`VICTORY_LICM_REGS`): `CS_Gather_Classified_0`'s outer loop holds 74 with the resolves
/// numbered (`VICTORY_GVN_ROOT=1`), 374 without, where the hoist alone would spill.
pub(crate) const DEFAULT_REGS: usize = 96;

/// The cap on the estimated dwords a loop reads that were defined before it, after the
/// table resolves are hoisted ([`super::licm_pressure::live_in`]); `None` = no cap
/// (`VICTORY_LICM_REGS=off`). Unset: [`DEFAULT_REGS`]; `=<n>`: `n`.
pub(crate) fn regs() -> Option<usize> {
    match std::env::var("VICTORY_LICM_REGS").ok().as_deref() {
        None | Some("") => Some(DEFAULT_REGS),
        Some("off" | "all") => None,
        Some(n) => n.parse::<usize>().ok().or(Some(DEFAULT_REGS)),
    }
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
