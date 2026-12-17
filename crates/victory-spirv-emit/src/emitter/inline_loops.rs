//! `VICTORY_GUARD_INLINE_LOOPS=1`: the guard and load helpers a loop of the entry point calls are
//! `Inline` copies; every other call keeps the `DontInline` helper.
//!
//! A `DontInline` call is a boundary the driver cannot schedule loads across: a loop that makes
//! `n` guarded loads per trip waits for `n` memory round trips one after the other, where the
//! console issues its `s_buffer_load`s back to back and waits once. `VICTORY_GUARD_INLINE=auto`
//! fixes that for every call of a module up to 256 KiB, but leaves the giants (the culling and
//! lighting kernels, 0.3-22 MB, 20-30 minutes of driver compile each) `DontInline`, and
//! inlining all of a giant's calls is what makes them giants. Calls inside loops are the ones that
//! repeat, so this pass copies the helpers they reach (and the helpers those call, down the
//! closure) as `Inline` functions and points the loop's calls at the copies. Code grows by the
//! copies' bodies at each call site in a loop, not at each call site of the module.
//!
//! A loop is the blocks laid out from its header up to its merge label (the emitter lays
//! structured loops out contiguously). Pointing a call at the wrong copy never changes what the
//! program computes, only how it is scheduled.
//!
//! The pass runs on the finished module, after `inline_auto` (which leaves nothing for it in a
//! module it inlined whole). A copy gets fresh ids for everything its body defines; decorations of
//! those ids (`NoContraction`) are copied with them, because a contracted multiply-add would
//! round differently. A body the id walker does not know (or an `OpSwitch`) leaves the module
//! unchanged.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::function_control::{DONT_INLINE, INLINE};
use victory_spirv::opt::{defined_id_index, rewrite_uses};

const OP_NAME: u32 = 5;
const OP_ENTRY_POINT: u32 = 15;
const OP_DECORATE: u32 = 71;
const OP_DECORATE_ID: u32 = 332;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_LOOP_MERGE: u32 = 246;
const OP_LABEL: u32 = 248;

/// Whether `VICTORY_GUARD_INLINE_LOOPS` is enabled (default on; `=0` off, or off when `VICTORY_GUARD_INLINE=0`).
pub(crate) fn enabled() -> bool {
    match std::env::var("VICTORY_GUARD_INLINE_LOOPS").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => std::env::var_os("VICTORY_GUARD_INLINE").is_none_or(|v| v != "0"),
    }
}

/// What one run did (for the tests and the translation log).
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Report {
    /// Calls in a loop pointed at an `Inline` copy.
    pub redirected: usize,
    /// `Inline` copies made.
    pub copies: usize,
}

struct Func {
    /// Instruction range `[first, end)` in the instruction list (`OpFunction` .. `OpFunctionEnd`).
    first: usize,
    end: usize,
    control: u32,
}

/// Rewrites `spirv` in place when the pass is on and finds something to do.
pub(crate) fn apply(spirv: &mut Vec<u8>, above_cap: bool) {
    if !enabled() && !above_cap {
        return;
    }
    if let Some((out, report)) = run(spirv) {
        tracing::debug!(redirected = report.redirected, copies = report.copies, "guard helpers inlined in loops");
        *spirv = out;
    }
}

pub(crate) fn run(spirv: &[u8]) -> Option<(Vec<u8>, Report)> {
    if spirv.len() % 4 != 0 || spirv.len() < 20 {
        return None;
    }
    let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    // Instruction starts (word offsets).
    let mut at = Vec::new();
    let mut p = 5;
    while p < words.len() {
        let n = (words[p] >> 16) as usize;
        if n == 0 || p + n > words.len() {
            return None;
        }
        at.push(p);
        p += n;
    }
    let op = |i: usize| words[at[i]] & 0xffff;
    let ops = |i: usize| &words[at[i] + 1..at.get(i + 1).copied().unwrap_or(words.len())];

    let mut funcs: HashMap<u32, Func> = HashMap::new();
    let mut entry = None;
    let mut open: Option<(u32, usize, u32)> = None;
    for i in 0..at.len() {
        match op(i) {
            OP_ENTRY_POINT if entry.is_none() => entry = Some(ops(i)[1]),
            OP_FUNCTION => open = Some((ops(i)[1], i, ops(i)[2])),
            OP_FUNCTION_END => {
                let (id, first, control) = open.take()?;
                funcs.insert(id, Func { first, end: i + 1, control });
            }
            _ => {}
        }
    }
    let main = funcs.get(&entry?)?;
    let pinned = super::inline_auto::pinned_ids(spirv);

    // Calls of the entry point inside a loop: (instruction index, callee).
    let mut label_at: HashMap<u32, usize> = HashMap::new();
    for i in main.first..main.end {
        if op(i) == OP_LABEL {
            label_at.insert(ops(i)[0], i);
        }
    }
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut header = main.first;
    for i in main.first..main.end {
        match op(i) {
            OP_LABEL => header = i,
            OP_LOOP_MERGE => {
                if let Some(&m) = label_at.get(&ops(i)[0]).filter(|&&m| m > header) {
                    spans.push((header, m));
                }
            }
            _ => {}
        }
    }
    let in_loop = |i: usize| spans.iter().any(|&(h, m)| h <= i && i < m);
    let sites: Vec<(usize, u32)> = (main.first..main.end)
        .filter(|&i| op(i) == OP_FUNCTION_CALL && in_loop(i))
        .map(|i| (i, ops(i)[2]))
        .filter(|(_, f)| funcs.get(f).is_some_and(|f| f.control & DONT_INLINE != 0) && !pinned.contains(f))
        .collect();
    if sites.is_empty() {
        return None;
    }

    // The closure of DontInline functions those calls reach.
    let mut closure: Vec<u32> = Vec::new();
    let mut seen: HashSet<u32> = HashSet::new();
    let mut work: Vec<u32> = sites.iter().map(|s| s.1).collect();
    while let Some(f) = work.pop() {
        if !seen.insert(f) {
            continue;
        }
        closure.push(f);
        let func = &funcs[&f];
        for i in func.first..func.end {
            if op(i) == OP_FUNCTION_CALL {
                let callee = ops(i)[2];
                if funcs.get(&callee).is_some_and(|c| c.control & DONT_INLINE != 0) && !pinned.contains(&callee) {
                    work.push(callee);
                }
            }
        }
    }
    closure.sort_unstable();

    // Fresh ids: the copy of each function, then each id its body defines.
    let mut next = words[3];
    let mut new_id = || {
        next += 1;
        next - 1
    };
    let mut remap: HashMap<u32, u32> = HashMap::new();
    for &f in &closure {
        remap.insert(f, new_id());
    }
    let mut local: HashSet<u32> = HashSet::new();
    for &f in &closure {
        let func = &funcs[&f];
        for i in func.first + 1..func.end {
            let idx = defined_id_index(op(i) as u16)?;
            if let Some(k) = idx {
                let id = *ops(i).get(k)?;
                local.insert(id);
                remap.insert(id, new_id());
            }
        }
    }

    // Copies, appended after the last function.
    let mut copies: Vec<u32> = Vec::new();
    for &f in &closure {
        let func = &funcs[&f];
        for i in func.first..func.end {
            let start = copies.len();
            copies.extend_from_slice(&words[at[i]..at[i] + 1 + ops(i).len()]);
            let body = &mut copies[start + 1..];
            if op(i) == OP_FUNCTION {
                body[1] = remap[&f];
                body[2] = INLINE;
                continue;
            }
            if let Some(k) = defined_id_index(op(i) as u16)? {
                body[k] = remap[&body[k]];
            }
            let table = &remap;
            if !rewrite_uses(op(i) as u16, body, |id| table.get(&id).copied().unwrap_or(id)) {
                return None;
            }
        }
    }

    // Decorations and names of what was copied.
    let mut names: Vec<u32> = Vec::new();
    let mut decos: Vec<u32> = Vec::new();
    for i in 0..at.len() {
        let o = ops(i);
        match op(i) {
            OP_NAME if o.first().is_some_and(|id| seen.contains(id)) => {
                names.extend_from_slice(&words[at[i]..at[i] + 1 + o.len()]);
                let k = names.len() - o.len();
                names[k] = remap[&o[0]];
            }
            OP_DECORATE | OP_DECORATE_ID if o.first().is_some_and(|id| local.contains(id)) => {
                decos.extend_from_slice(&words[at[i]..at[i] + 1 + o.len()]);
                let k = decos.len() - o.len();
                decos[k] = remap[&o[0]];
            }
            _ => {}
        }
    }

    // Point the loop's calls at the copies.
    let mut patch: HashMap<usize, u32> = HashMap::new();
    for &(i, callee) in &sites {
        patch.insert(at[i] + 3, remap[&callee]);
    }

    // The new module: the names after the debug prefix, the decorations after the annotations,
    // the copies at the end.
    let debug_end = (0..at.len()).take_while(|&i| matches!(op(i), 2..=17 | 330 | 331)).last().map_or(0, |i| i + 1);
    let note_end = (debug_end..at.len()).take_while(|&i| matches!(op(i), 71..=75 | 332 | 333)).last().map_or(debug_end, |i| i + 1);
    let mut out: Vec<u32> = Vec::with_capacity(words.len() + copies.len() + names.len() + decos.len());
    out.extend_from_slice(&words[..5]);
    out[3] = next;
    for i in 0..at.len() {
        if i == debug_end {
            out.extend_from_slice(&names);
        }
        if i == note_end {
            out.extend_from_slice(&decos);
        }
        let end = at.get(i + 1).copied().unwrap_or(words.len());
        let from = out.len();
        out.extend_from_slice(&words[at[i]..end]);
        if let Some(&callee) = patch.get(&(at[i] + 3)) {
            out[from + 3] = callee;
        }
    }
    out.extend_from_slice(&copies);
    let bytes: Vec<u8> = out.iter().flat_map(|w| w.to_le_bytes()).collect();
    Some((bytes, Report { redirected: sites.len(), copies: closure.len() }))
}
