//! `VICTORY_ATOMIC64_TIGHT=1` (keyed, off): the smallest critical section for the 64-bit image atomics
//! (`image_atomic64.rs`), unordered, instead of the whole program in primitive order (`interlock::wrap`).
//!
//! Begin goes to the lowest block that dominates every access of the `Coherent` aliases, End to the first block
//! behind the last one. The extension asks for exactly one Begin and one End on every path, so a path that leaves
//! the program without coming by (an alpha kill before the atomic) gets an empty pair before its exit, and one
//! that leaves from inside gets its End there. Loops are never cut: a point inside one moves out of it.
//!
//! Unordered: a maximum is the same in any order, and the console's atomic promises none. A POPS program keeps
//! `wrap`. Every result is checked by [`sound`]; what does not fit falls back to `wrap`.

use std::collections::HashSet;

use super::cfg_dom::Intervals;
use super::cfg_graph::{reachable_from_entry, reachable_preds};

const BEGIN: u32 = 1 << 16 | 5364;
const END: u32 = 1 << 16 | 5365;
const ORDERED: u32 = 5366;
const UNORDERED: u32 = 5367;

/// Read once; tests flip it.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let read = || std::env::var("VICTORY_ATOMIC64_TIGHT").is_ok_and(|v| v.trim() == "1");
    if cfg!(test) { read() } else { *ON.get_or_init(read) }
}

/// One instruction: where it starts, its opcode and its words after the first.
type Inst<'a> = (usize, u32, &'a [u32]);

fn insts(words: &[u32]) -> Option<Vec<Inst<'_>>> {
    let (mut at, mut out) = (5, vec![]);
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 || at + count > words.len() {
            return None;
        }
        out.push((at, words[at] & 0xffff, &words[at + 1..at + count]));
        at += count;
    }
    Some(out)
}

#[derive(Default)]
struct Block {
    label: u32,
    /// Word offset behind the label, the phis and the variables; of the merge or branch that ends the block.
    top: usize,
    bottom: usize,
    /// Word offsets of the first access and behind the last one.
    access: Option<(usize, usize)>,
    /// Return, kill or terminate.
    exit: bool,
    targets: Vec<u32>,
}

/// The entry function's blocks, or `None` when an access cannot be followed to its variable.
fn blocks(all: &[Inst<'_>]) -> Option<Vec<Block>> {
    let entry = all.iter().find(|i| i.1 == 15)?.2[1];
    // Everything derived from a `Coherent` variable: chains and loads of it.
    let mut coherent: HashSet<u32> = all.iter().filter(|i| i.1 == 71 && i.2[1] == 23).map(|i| i.2[0]).collect();
    let (mut out, mut inside): (Vec<Block>, bool) = (vec![], false);
    for &(at, op, a) in all {
        let end = at + 1 + a.len();
        match op {
            54 => inside = a[1] == entry,
            56 => inside = false,
            5364 | 5365 => return None,
            _ => {}
        }
        let access = match op {
            61 | 65 | 66 if coherent.contains(&a[2]) => {
                coherent.insert(a[1]);
                false
            }
            98 => coherent.contains(&a[2]),
            99 => coherent.contains(&a[0]),
            // Names, decorations, the entry point's interface, the declaration.
            5 | 6 | 15 | 59 | 71 | 72 => false,
            // Only operations that could take the image or its pointer elsewhere.
            57 | 60 | 62 | 63 | 83 | 100 | 169 | 245 | 400 if a.iter().any(|w| coherent.contains(w)) => return None,
            _ => false,
        };
        if access && !inside {
            return None;
        }
        if !inside {
            continue;
        }
        if op == 248 {
            out.push(Block { label: a[0], top: end, ..Block::default() });
            continue;
        }
        let Some(b) = out.last_mut() else { continue };
        if matches!(op, 245 | 59 | 8 | 317) && b.top == at {
            b.top = end;
        }
        if access {
            b.access = Some((b.access.map_or(at, |s| s.0), end));
        }
        if matches!(op, 246 | 247 | 249..=253 | 255 | 4416) && b.bottom == 0 {
            b.bottom = at;
        }
        match op {
            249 => b.targets = vec![a[0]],
            250 => b.targets = a[1..3].to_vec(),
            // Every word: a literal that happens to be a label only adds an edge, `sound` sees the same graph.
            251 => b.targets = a[1..].to_vec(),
            252 | 253 | 4416 => b.exit = true,
            _ => {}
        }
    }
    Some(out)
}

fn successors(blocks: &[Block]) -> Vec<Vec<usize>> {
    let at: std::collections::HashMap<u32, usize> = blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    blocks.iter().map(|b| b.targets.iter().filter_map(|t| at.get(t).copied()).collect()).collect()
}

/// Blocks on a path of at least one edge from `from`.
fn after(succs: &[Vec<usize>], from: usize) -> Vec<bool> {
    let (mut seen, mut stack) = (vec![false; succs.len()], succs[from].clone());
    while let Some(b) = stack.pop() {
        if !std::mem::replace(&mut seen[b], true) {
            stack.extend(&succs[b]);
        }
    }
    seen
}

/// `wrapped` (by `interlock::wrap`) with the small section in place of the whole-program one, where it fits.
pub(crate) fn tighten(wrapped: Vec<u8>) -> Vec<u8> {
    let words: Vec<u32> = wrapped.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let Some(all) = insts(&words) else { return wrapped };
    let mut bare: Vec<u8> = wrapped[..20].to_vec();
    for (at, _, a) in all.iter().filter(|i| !matches!(i.1, 5364 | 5365)) {
        bare.extend_from_slice(&wrapped[at * 4..(at + 1 + a.len()) * 4]);
    }
    place(&bare).unwrap_or(wrapped)
}

/// `spirv`, without a section, with the small one, or `None` (the caller wraps the whole program).
pub(crate) fn place(spirv: &[u8]) -> Option<Vec<u8>> {
    if spirv.len() % 4 != 0 || spirv.len() < 20 {
        return None;
    }
    let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let all = insts(&words)?;
    let blocks = blocks(&all)?;
    let succs = successors(&blocks);
    let reach = reachable_from_entry(&succs);
    let preds = reachable_preds(&succs, &reach);
    let (dom, _, idom) = Intervals::build(&reach, &preds);
    let accesses: Vec<usize> = (0..blocks.len()).filter(|&b| reach[b] && blocks[b].access.is_some()).collect();
    let exits: Vec<usize> = (0..blocks.len()).filter(|&b| reach[b] && blocks[b].exit).collect();
    // A block both sides of which stay consistent: outside every loop, and no exit is reached both through it
    // and around it.
    let cut = |b: usize, from: &[bool]| !from[b] && exits.iter().all(|&x| !from[x] || dom.contains(b, x));

    let mut begin = *accesses.first()?;
    while !(accesses.iter().all(|&a| dom.contains(begin, a)) && cut(begin, &after(&succs, begin))) {
        if begin == 0 {
            return None;
        }
        begin = idom[begin];
    }
    let mut ends: Vec<usize> = vec![];
    for b in (0..blocks.len()).filter(|&b| reach[b] && dom.contains(begin, b)) {
        if ends.iter().any(|&e| dom.contains(e, b)) {
            continue;
        }
        let from = after(&succs, b);
        if (b != begin || blocks[b].access.is_some()) && !accesses.iter().any(|&a| from[a]) && cut(b, &from) {
            ends.push(b);
        }
    }

    let mut puts: Vec<(usize, u32)> = vec![];
    let at = &blocks[begin];
    puts.push((at.access.map_or(at.bottom, |s| s.0), BEGIN));
    for &e in &ends {
        puts.push((blocks[e].access.map_or(blocks[e].top, |s| s.1), END));
    }
    for &x in &exits {
        if !dom.contains(begin, x) {
            puts.extend([(blocks[x].bottom, BEGIN), (blocks[x].bottom, END)]);
        } else if !ends.iter().any(|&e| dom.contains(e, x)) {
            puts.push((blocks[x].bottom, END));
        }
    }
    puts.sort_by_key(|p| p.0); // stable: an empty pair keeps its order
    let mut out: Vec<u32> = Vec::with_capacity(words.len() + puts.len());
    let mut from = 0;
    for (at, word) in puts {
        out.extend_from_slice(&words[from..at]);
        out.push(word);
        from = at;
    }
    out.extend_from_slice(&words[from..]);
    let modes: Vec<usize> =
        insts(&out)?.iter().filter(|i| i.1 == 16 && i.2.get(1) == Some(&ORDERED)).map(|i| i.0 + 2).collect();
    for at in modes {
        out[at] = UNORDERED;
    }
    sound(&out)?.then(|| out.iter().flat_map(|w| w.to_le_bytes()).collect())
}

/// Whether every path of the entry function runs one Begin, then one End, with every access between them.
fn sound(words: &[u32]) -> Option<bool> {
    let all = insts(words)?;
    // The graph and the accesses again, from the finished module without its pairs.
    let plain: Vec<Inst<'_>> = all.iter().copied().filter(|i| !matches!(i.1, 5364 | 5365)).collect();
    let blocks = blocks(&plain)?;
    let succs = successors(&blocks);
    let marks: Vec<(usize, u32)> = all.iter().filter(|i| matches!(i.1, 5364 | 5365)).map(|i| (i.0, i.1)).collect();
    let starts: Vec<usize> = blocks.iter().map(|b| b.top).collect();
    let ends: Vec<usize> = blocks.iter().map(|b| b.bottom).collect();
    // 0 before the section, 1 in it, 2 behind it.
    let mut state: Vec<Option<u8>> = vec![None; blocks.len()];
    let mut stack = vec![(0usize, 0u8)];
    while let Some((b, came)) = stack.pop() {
        match state[b] {
            Some(s) if s == came => continue,
            Some(_) => return Some(false),
            None => state[b] = Some(came),
        }
        let (mut now, mut held) = (came, (0, usize::MAX));
        if came == 0 {
            held.0 = usize::MAX;
        }
        // The merge or branch may stand behind a mark put at `bottom`.
        for &(at, op) in marks.iter().filter(|m| m.0 >= starts[b] && m.0 < ends[b]) {
            match (op, now) {
                (5364, 0) => (now, held.0) = (1, at),
                (5365, 1) => (now, held.1) = (2, at),
                _ => return Some(false),
            }
        }
        if let Some((first, last)) = blocks[b].access
            && (came == 2 || held.0 > first || held.1 < last)
        {
            return Some(false);
        }
        if blocks[b].exit && now != 2 {
            return Some(false);
        }
        stack.extend(succs[b].iter().map(|&s| (s, now)));
    }
    Some(true)
}
