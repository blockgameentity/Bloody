//! `VICTORY_TYPED_UNSWITCH` (default on, `=0` off; only has an effect with `VICTORY_TYPED_FORMAT`): loop unswitching on
//! the typed-format codes a loop reads.
//!
//! A typed MUBUF access is `code = format_word(view); if (code != 0) { typed_ld(...) } else { plain }`. With
//! `VICTORY_GVN_FORMAT` + `VICTORY_RESOLVE_LICM` the `code` of a view the loop does not change is computed before the loop,
//! but each access still branches on it: `CS_SmallMatMulOperation` (a5008a46) kept 56 `typed_ld` call sites and 56
//! branches in its hot loop, which the driver cannot batch loads across. The plain case (every code 0: 32-bit channels) is
//! the common one, so the loop is emitted twice, selected once at its entry:
//!
//! ```text
//! Q: any = (code_1 != 0) | (code_2 != 0) | ...; OpSelectionMerge M; OpBranchConditional any H Hc
//! Hc..: the loop with every branch on an invariant code replaced by `OpBranch plain`, its typed blocks dropped
//! H..:  the loop as it was (the general one)
//! M:    the code after the loop
//! ```
//!
//! Needs a loop with one outside predecessor that ends in `OpBranch`, whose only exit is its merge block, whose values are
//! used only inside it, and typed branches that are closed regions. A loop of more than `VICTORY_TYPED_UNSWITCH_MAX`
//! instructions (default 16000), with fewer than `VICTORY_TYPED_UNSWITCH_MIN` (8) typed branches, with more than 200 duplicated non-typed instructions per typed branch, or reading more than `VICTORY_TYPED_UNSWITCH_CODES` distinct codes (default 96) stays.
//! Loops inside an unswitched one are not unswitched again. The codes are descriptor words, uniform in practice; a
//! per-lane split of the two versions would still compute each lane's own answer.

use std::collections::{HashMap, HashSet};

use victory_spirv::opt::{defined_id_index, rewrite_uses};

const OP_ENTRY_POINT: u32 = 15;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_CONTROL_BARRIER: u32 = 224;
const OP_PHI: u32 = 245;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_SWITCH: u32 = 251;
const OP_INOTEQUAL: u32 = 171;
const OP_LOGICAL_OR: u32 = 166;
const OP_UNREACHABLE: u32 = 255;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COPY_OBJECT: u32 = 83;
const OP_DECORATE: u32 = 71;
const OP_DECORATE_ID: u32 = 332;

/// Whether `VICTORY_TYPED_UNSWITCH` is not `0`.
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_TYPED_UNSWITCH").is_none_or(|v| v != "0")
}

fn env_num(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// What a run did.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Report {
    /// Loops emitted twice.
    pub loops: usize,
    /// Typed branches the plain copies no longer have.
    pub branches: usize,
}

/// `formats`: ids of the `format_word` helper; `extracts`: `(helper_id, field)` of pre-resolved formats.
pub(crate) fn apply(spirv: &mut Vec<u8>, formats: &[u32], extracts: &[(u32, u32)]) {
    if enabled() && (!formats.is_empty() || !extracts.is_empty()) {
        let (out, report) = run_with_extracts(spirv, formats, extracts);
        if report.loops > 0 {
            tracing::debug!(loops = report.loops, branches = report.branches, "typed-format loops unswitched");
            *spirv = out;
        }
    }
}

/// Unswitches loops until none is left (at most eight rounds).
#[allow(dead_code)] pub(crate) fn run(spirv: &[u8], formats: &[u32]) -> (Vec<u8>, Report) {
    run_with_extracts(spirv, formats, &[])
}

/// Unswitches loops recognizing both `format_word` calls and `OpCompositeExtract` from `extracts`.
pub(crate) fn run_with_extracts(spirv: &[u8], formats: &[u32], extracts: &[(u32, u32)]) -> (Vec<u8>, Report) {
    let mut report = Report::default();
    if spirv.len() % 4 != 0 || spirv.len() < 20 {
        return (spirv.to_vec(), report);
    }
    let mut words: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    let mut done: HashSet<u32> = HashSet::new();
    for _ in 0..8 {
        match round(&words, formats, extracts, &mut done) {
            Some((next, branches)) => {
                words = next;
                report.loops += 1;
                report.branches += branches;
            }
            None => break,
        }
    }
    (words.iter().flat_map(|w| w.to_le_bytes()).collect(), report)
}

/// Rewrites the id operands of an instruction (`false` for an opcode the id walker does not know).
fn map_ids(op: u32, ops: &mut [u32], f: &mut dyn FnMut(u32) -> u32) -> bool {
    if op == OP_SWITCH {
        ops[0] = f(ops[0]);
        ops[1] = f(ops[1]);
        for c in ops[2..].chunks_mut(2) {
            c[1] = f(c[1]);
        }
        return true;
    }
    rewrite_uses(op as u16, ops, f)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum FormatVal {
    Call(u32),
    Extract { ty: u32, comp: u32, field: u32 },
}

struct Site {
    sel: usize,
    code: FormatVal,
    t: usize,
    p: usize,
    p_id: u32,
    bool_ty: u32,
    zero: u32,
}

fn round(words: &[u32], formats: &[u32], extracts: &[(u32, u32)], done: &mut HashSet<u32>) -> Option<(Vec<u32>, usize)> {
    let mut at: Vec<usize> = Vec::new();
    let mut p = 5;
    while p < words.len() {
        let n = (words[p] >> 16) as usize;
        if n == 0 || p + n > words.len() {
            return None;
        }
        at.push(p);
        p += n;
    }
    let n_ins = at.len();
    let op = |i: usize| words[at[i]] & 0xffff;
    let ops = |i: usize| &words[at[i] + 1..at.get(i + 1).copied().unwrap_or(words.len())];

    let entry = (0..n_ins).find(|&i| op(i) == OP_ENTRY_POINT).map(|i| ops(i)[1])?;
    let fs = (0..n_ins).find(|&i| op(i) == OP_FUNCTION && ops(i)[1] == entry)?;
    let fe = (fs..n_ins).find(|&i| op(i) == OP_FUNCTION_END)?;
    let mut label_at: HashMap<u32, usize> = HashMap::new();
    let mut def: HashMap<u32, usize> = HashMap::new();
    let consts: HashMap<u32, u32> = (0..n_ins).filter(|&i| op(i) == 43 && ops(i).len() == 3).map(|i| (ops(i)[1], ops(i)[2])).collect();
    for i in fs..fe {
        if op(i) == OP_LABEL {
            label_at.insert(ops(i)[0], i);
        } else if let Some(k) = defined_id_index(op(i) as u16)? {
            def.insert(ops(i)[k], i);
        }
    }
    // First and last use of each id in the entry function, and every reference to a label.
    let mut used: HashMap<u32, (usize, usize)> = HashMap::new();
    let mut refs: Vec<(usize, u32)> = Vec::new();
    for i in fs..fe {
        let mut copy = ops(i).to_vec();
        if !map_ids(op(i), &mut copy, &mut |id| {
            used.entry(id).or_insert((i, i)).1 = i;
            id
        }) {
            return None;
        }
        let o = ops(i);
        match op(i) {
            OP_BRANCH | OP_SELECTION_MERGE => refs.push((i, o[0])),
            OP_BRANCH_CONDITIONAL => refs.extend([(i, o[1]), (i, o[2])]),
            OP_LOOP_MERGE => refs.extend([(i, o[0]), (i, o[1])]),
            OP_SWITCH => {
                refs.push((i, o[1]));
                refs.extend(o[2..].chunks(2).map(|c| (i, c[1])));
            }
            _ => {}
        }
    }
    let defined_at = |i: usize| if op(i) == OP_LABEL { None } else { defined_id_index(op(i) as u16).flatten() };
    // Every id defined in `[a, b)` is used only there.
    let closed = |a: usize, b: usize| (a..b).all(|i| defined_at(i).is_none_or(|k| used.get(&ops(i)[k]).is_none_or(|&(lo, hi)| lo >= a && hi < b)));

    const MAX_INSNS_PER_SITE: usize = 200;
    let max_size = env_num("VICTORY_TYPED_UNSWITCH_MAX", 16000);
    let max_codes = env_num("VICTORY_TYPED_UNSWITCH_CODES", 96);
    let min_sites = env_num("VICTORY_TYPED_UNSWITCH_MIN", 8).max(1);
    // Loops, largest first: (header label index, merge label index).
    let mut loops: Vec<(usize, usize)> = Vec::new();
    for i in fs..fe {
        if op(i) == OP_LOOP_MERGE {
            let h = (fs..i).rev().find(|&k| op(k) == OP_LABEL)?;
            if let Some(&mi) = label_at.get(&ops(i)[0]).filter(|&&m| m > i) {
                loops.push((h, mi));
            }
        }
    }
    loops.sort_by_key(|&(h, m)| std::cmp::Reverse(m - h));
    for &(h, mi) in &loops {
        let (hid, mid) = (ops(h)[0], ops(mi)[0]);
        if done.contains(&hid) || mi - h > max_size {
            continue;
        }
        let inside = |i: usize| (h..mi).contains(&i);
        let in_label = |t: u32| label_at.get(&t).is_some_and(|&l| inside(l));
        // One way in (an `OpBranch` to the header), one way out (the merge block).
        let entering: Vec<(usize, u32)> = refs.iter().copied().filter(|&(i, t)| !inside(i) && in_label(t)).collect();
        // A merge block no path reaches (`OpLabel; OpUnreachable`, laid out at the function's end) that only this loop names.
        let stub = |t: u32| label_at.get(&t).is_some_and(|&l| !inside(l) && op(l + 1) == OP_UNREACHABLE && refs.iter().filter(|&&(_, x)| x == t).all(|&(i, _)| inside(i)));
        let tr = |m: &str| if std::env::var_os("VICTORY_TYPED_UNSWITCH_TRACE").is_some() { eprintln!("unswitch loop h={h} len={}: {m}", mi - h) };
        // A lane-dependent branch around two copies would send different
        // invocations to different dynamic instances of a workgroup barrier.
        if (h..mi).any(|i| op(i) == OP_CONTROL_BARRIER) {
            tr("barrier");
            continue;
        }
        let [(pt, th)] = entering[..] else { tr(&format!("{} entries", entering.len())); continue };
        if th != hid || op(pt) != OP_BRANCH || !refs.iter().filter(|&&(i, _)| inside(i)).all(|&(_, t)| in_label(t) || t == mid || stub(t)) {
            tr("entry or exit shape");
            continue;
        }
        let mut stubs: Vec<u32> = refs.iter().filter(|&&(i, t)| inside(i) && stub(t)).map(|&(_, t)| t).collect();
        stubs.sort_unstable();
        stubs.dedup();
        if op(mi + 1) == OP_PHI || !closed(h, mi) {
            tr(if op(mi + 1) == OP_PHI { "phi in merge" } else { "value used outside" });
            continue;
        }
        // The branches on an invariant typed code.
        let mut sites: Vec<Site> = Vec::new();
        for j in h + 1..mi {
            if op(j) != OP_BRANCH_CONDITIONAL || op(j - 1) != OP_SELECTION_MERGE {
                continue;
            }
            let Some(&c) = def.get(&ops(j)[0]).filter(|&&c| op(c) == OP_INOTEQUAL) else { continue };
            let (bool_ty, mut code, zero) = (ops(c)[0], ops(c)[2], ops(c)[3]);
            while let Some(&k) = def.get(&code).filter(|&&k| op(k) == OP_COPY_OBJECT) {
                code = ops(k)[2];
            }
            if consts.get(&zero) != Some(&0) {
                continue;
            }
            let Some(&k) = def.get(&code) else { continue };
            let fmt = if op(k) == OP_FUNCTION_CALL && formats.contains(&ops(k)[2]) && !inside(k) {
                FormatVal::Call(code)
            } else if op(k) == OP_COMPOSITE_EXTRACT && ops(k).len() == 4 {
                let (ty, mut comp, field) = (ops(k)[0], ops(k)[2], ops(k)[3]);
                while let Some(&ck) = def.get(&comp).filter(|&&ck| op(ck) == OP_COPY_OBJECT) {
                    comp = ops(ck)[2];
                }
                let Some(&ck) = def.get(&comp) else { continue };
                if op(ck) != OP_FUNCTION_CALL || !extracts.contains(&(ops(ck)[2], field)) || inside(ck) {
                    continue;
                }
                if !inside(k) {
                    FormatVal::Call(code)
                } else {
                    FormatVal::Extract { ty, comp, field }
                }
            } else {
                continue;
            };
            let (Some(&t), Some(&pl), Some(&m2)) = (label_at.get(&ops(j)[1]), label_at.get(&ops(j)[2]), label_at.get(&ops(j - 1)[0])) else { continue };
            if !(h < t && t < pl && pl < m2 && m2 < mi) || op(m2 + 1) == OP_PHI || !closed(t, pl) {
                continue;
            }
            let span = |i: usize| (t..pl).contains(&i);
            let in_span = |tg: u32| label_at.get(&tg).is_some_and(|&l| span(l));
            let enters = refs.iter().filter(|&&(i, tg)| !span(i) && in_span(tg)).count();
            let leaves = refs.iter().filter(|&&(i, tg)| span(i) && !in_span(tg) && tg != ops(j - 1)[0]).count();
            if enters == 1 && leaves == 0 {
                sites.push(Site { sel: j - 1, code: fmt, t, p: pl, p_id: ops(j)[2], bool_ty, zero });
            }
        }
        let mut codes: Vec<FormatVal> = sites.iter().map(|s| s.code).collect();
        codes.sort_unstable();
        codes.dedup();
        let (mut typed_len, mut prev_end) = (0usize, 0usize);
        for s in &sites {
            let start = s.t.max(prev_end);
            if s.p > start {
                typed_len += s.p - start;
                prev_end = s.p;
            }
        }
        let plain_len = (mi - h).saturating_sub(typed_len);
        tr(&format!("{} sites, {} codes, {} plain ({}/site)", sites.len(), codes.len(), plain_len, plain_len.checked_div(sites.len()).unwrap_or(0)));
        if sites.len() < min_sites || codes.len() > max_codes || plain_len > sites.len().saturating_mul(MAX_INSNS_PER_SITE) {
            continue;
        }
        for &(h2, m2) in &loops {
            if h <= h2 && m2 <= mi {
                done.insert(ops(h2)[0]);
            }
        }
        let n = sites.len();
        return Some((rebuild(words, &at, fs, (h, mi), pt, &sites, &codes, &stubs)?, n));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn rebuild(words: &[u32], at: &[usize], fs: usize, (h, mi): (usize, usize), pt: usize, sites: &[Site], codes: &[FormatVal], stubs: &[u32]) -> Option<Vec<u32>> {
    let n_ins = at.len();
    let end_of = |i: usize| at.get(i + 1).copied().unwrap_or(words.len());
    let op = |i: usize| words[at[i]] & 0xffff;
    let ops = |i: usize| &words[at[i] + 1..end_of(i)];
    let (hid, mid) = (ops(h)[0], ops(mi)[0]);
    let pre = (fs..pt).rev().find(|&k| op(k) == OP_LABEL).map(|k| ops(k)[0])?;
    let mut next = words[3];
    let mut fresh = || {
        next += 1;
        next - 1
    };
    let (q, mnew, mc) = (fresh(), fresh(), fresh());
    let mut remap: HashMap<u32, u32> = HashMap::from([(mid, mc)]);
    for i in h..mi {
        let k = if op(i) == OP_LABEL { Some(0) } else { defined_id_index(op(i) as u16)?.map(|_| 1) };
        if let Some(k) = k {
            remap.insert(ops(i)[k], fresh());
        }
    }
    for &s in stubs {
        remap.insert(s, fresh());
    }
    let drop_span =|i: usize| sites.iter().any(|s| (s.t..s.p).contains(&i));
    let ins = |out: &mut Vec<u32>, op: u32, ops: &[u32]| {
        out.push(((ops.len() as u32 + 1) << 16) | op);
        out.extend_from_slice(ops);
    };

    // The plain copy.
    let mut clone: Vec<u32> = Vec::new();
    for i in h..mi {
        if drop_span(i) || sites.iter().any(|s| s.sel == i) {
            continue;
        }
        if let Some(s) = sites.iter().find(|s| s.sel + 1 == i) {
            ins(&mut clone, OP_BRANCH, &[remap[&s.p_id]]);
            continue;
        }
        let start = clone.len();
        clone.extend_from_slice(&words[at[i]..end_of(i)]);
        let body = &mut clone[start + 1..];
        if op(i) == OP_LABEL {
            body[0] = remap[&body[0]];
            continue;
        }
        if let Some(k) = defined_id_index(op(i) as u16)?.map(|_| 1) {
            body[k] = remap[&body[k]];
        }
        if !map_ids(op(i), body, &mut |id| remap.get(&id).copied().unwrap_or(id)) {
            return None;
        }
        if op(i) == OP_PHI {
            for c in body[2..].chunks_mut(2) {
                if c[1] == pre {
                    c[1] = q;
                }
            }
        }
    }

    // The entry block.
    let mut qb: Vec<u32> = Vec::new();
    ins(&mut qb, OP_LABEL, &[q]);
    let mut any: Option<u32> = None;
    for &code in codes {
        let s = sites.iter().find(|s| s.code == code)?;
        let val = match code {
            FormatVal::Call(id) => id,
            FormatVal::Extract { ty, comp, field } => {
                let v = fresh();
                ins(&mut qb, OP_COMPOSITE_EXTRACT, &[ty, v, comp, field]);
                v
            }
        };
        let n = fresh();
        ins(&mut qb, OP_INOTEQUAL, &[s.bool_ty, n, val, s.zero]);
        any = Some(match any {
            None => n,
            Some(a) => {
                let o = fresh();
                ins(&mut qb, OP_LOGICAL_OR, &[s.bool_ty, o, a, n]);
                o
            }
        });
    }
    ins(&mut qb, OP_SELECTION_MERGE, &[mid, 0]);
    ins(&mut qb, OP_BRANCH_CONDITIONAL, &[any?, hid, remap[&hid]]);
    ins(&mut clone, OP_LABEL, &[mc]);
    ins(&mut clone, OP_BRANCH, &[mid]);
    for s in stubs {
        ins(&mut clone, OP_LABEL, &[remap[s]]);
        ins(&mut clone, OP_UNREACHABLE, &[]);
    }

    // Decorations of the copied ids.
    let debug_end = (0..n_ins).take_while(|&i| matches!(op(i), 2..=17 | 330 | 331)).last().map_or(0, |i| i + 1);
    let note_end = (debug_end..n_ins).take_while(|&i| matches!(op(i), 71..=75 | 332 | 333)).last().map_or(debug_end, |i| i + 1);
    let mut decos: Vec<u32> = Vec::new();
    for i in debug_end..note_end {
        if matches!(op(i), OP_DECORATE | OP_DECORATE_ID) && ops(i).first().is_some_and(|id| remap.contains_key(id) && *id != mid) {
            let start = decos.len();
            decos.extend_from_slice(&words[at[i]..end_of(i)]);
            decos[start + 1] = remap[&decos[start + 1]];
        }
    }

    let mut out: Vec<u32> = Vec::with_capacity(words.len() + clone.len() + qb.len() + decos.len() + 8);
    out.extend_from_slice(&words[..5]);
    out[3] = next;
    for i in 0..n_ins {
        if i == note_end {
            out.extend_from_slice(&decos);
        }
        if i == h {
            out.extend_from_slice(&qb);
            out.extend_from_slice(&clone);
        }
        if i == mi {
            ins(&mut out, OP_LABEL, &[mnew]);
            ins(&mut out, OP_BRANCH, &[mid]);
        }
        if i == pt {
            ins(&mut out, OP_BRANCH, &[q]);
            continue;
        }
        let start = out.len();
        out.extend_from_slice(&words[at[i]..end_of(i)]);
        if (h..mi).contains(&i) {
            let body = &mut out[start + 1..];
            if matches!(op(i), OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_LOOP_MERGE | OP_SWITCH) {
                map_ids(op(i), body, &mut |id| if id == mid { mnew } else { id });
            } else if op(i) == OP_PHI {
                for c in body[2..].chunks_mut(2) {
                    if c[1] == pre {
                        c[1] = q;
                    }
                }
            }
        }
    }
    Some(out)
}
