//! Static cost of one translated module (the `spirv` and `loop calls` cells of
//! a `tax` line), from its words alone.
//!
//! * `insts`: instructions inside function bodies (helpers included once),
//!   without labels, merge declarations, debug lines or function brackets -- what the driver is
//!   handed to compile, against the console program's instruction count.
//! * the **hottest loop** of the entry point: every `OpLoopMerge` header's
//!   loop is the blocks laid out from its header label up to its merge label
//!   (the emitter lays structured loops out contiguously); each
//!   `OpFunctionCall` of the entry point is charged to the innermost loop
//!   holding it, and the loop with the most calls is the hot one. Its count
//!   is calls *per iteration* of that loop: the pointer guard and descriptor
//!   resolve helpers (`guarded_*`, `ptr_check_*`, `resolve_*`) a trip pays.
//! * `dont_inline`: of those, calls whose callee is declared `DontInline`
//!   (the driver keeps them out of line: a real call per access).

use std::collections::HashMap;
use std::sync::OnceLock;

/// Whether the Blood single-pass `spirv_cost` / `packfile` kernels are enabled
/// (default ON; `VICTORY_BLOOD_SPIRV_COST=0` opts out).
pub fn blood_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_BLOOD_SPIRV_COST").is_some_and(|v| v == "0"))
}

const MAGIC: u32 = 0x0723_0203;
const OP_NAME: u32 = 5;
const OP_LINE: u32 = 8;
const OP_ENTRY_POINT: u32 = 15;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_NO_LINE: u32 = 317;
const DONT_INLINE: u32 = 0x2;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpirvCost {
    pub bytes: u64,
    pub insts: u64,
    pub functions: u32,
    /// Loops of the entry point.
    pub loops: u32,
    /// Helper calls per iteration of the hottest loop (0 = no call inside any loop).
    pub loop_calls: u32,
    /// Of `loop_calls`, calls to `DontInline` helpers.
    pub loop_dont_inline: u32,
    /// Instructions of the hottest loop's own blocks (nested loops excluded).
    pub loop_insts: u32,
    /// Every `OpFunctionCall` of the module, and how many go to `DontInline` / guard / resolve helpers.
    pub calls: u32,
    pub dont_inline: u32,
    pub guard: u32,
    pub resolve: u32,
}

fn string(words: &[u32]) -> String {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take_while(|b| *b != 0).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Labels, merge declarations and debug lines: not code.
fn structural(op: u32) -> bool {
    matches!(op, OP_LABEL | OP_LOOP_MERGE | OP_SELECTION_MERGE | OP_LINE | OP_NO_LINE)
}

fn is_guard(name: &str) -> bool {
    name.starts_with("guarded_") || name.starts_with("ptr_check")
}

/// The module's static cost, or `None` when the words are not a SPIR-V module.
pub fn analyse(words: &[u32]) -> Option<SpirvCost> {
    if blood_enabled() {
        match victory_blood::spirv_cost::analyse(words) {
            victory_blood::spirv_cost::AnalyseStatus::Invalid => return None,
            victory_blood::spirv_cost::AnalyseStatus::Ok(c) => {
                return Some(SpirvCost {
                    bytes: c.bytes,
                    insts: c.insts,
                    functions: c.functions,
                    loops: c.loops,
                    loop_calls: c.loop_calls,
                    loop_dont_inline: c.loop_dont_inline,
                    loop_insts: c.loop_insts,
                    calls: c.calls,
                    dont_inline: c.dont_inline,
                    guard: c.guard,
                    resolve: c.resolve,
                });
            }
            victory_blood::spirv_cost::AnalyseStatus::Fallback => {}
        }
    }
    analyse_rust(words)
}

fn analyse_rust(words: &[u32]) -> Option<SpirvCost> {
    if words.len() < 5 || words[0] != MAGIC {
        return None;
    }
    // (op, start) of every instruction.
    let mut insts: Vec<(u32, usize)> = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let (wc, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        if wc == 0 || at + wc > words.len() {
            return None;
        }
        insts.push((op, at));
        at += wc;
    }
    let operand = |i: usize, k: usize| words.get(insts[i].1 + k).copied().unwrap_or(0);
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut control: HashMap<u32, u32> = HashMap::new();
    let mut entry = None;
    for (i, &(op, start)) in insts.iter().enumerate() {
        let wc = (words[start] >> 16) as usize;
        match op {
            OP_NAME => {
                names.insert(operand(i, 1), string(&words[start + 2..start + wc]));
            }
            OP_ENTRY_POINT if entry.is_none() => entry = Some(operand(i, 2)),
            OP_FUNCTION => {
                control.insert(operand(i, 2), operand(i, 3));
            }
            _ => {}
        }
    }
    let mut cost = SpirvCost { bytes: words.len() as u64 * 4, functions: control.len() as u32, ..SpirvCost::default() };
    let (mut current, mut in_entry) = (None, false);
    // Entry-point layout: label id -> index, loop (header index, merge id), call (index, callee).
    let mut labels: HashMap<u32, usize> = HashMap::new();
    let mut loops: Vec<(usize, u32)> = Vec::new();
    let mut calls: Vec<(usize, u32)> = Vec::new();
    let mut block = 0usize;
    for (i, &(op, _)) in insts.iter().enumerate() {
        match op {
            OP_FUNCTION => {
                current = Some(operand(i, 2));
                in_entry = current == entry;
            }
            OP_FUNCTION_END => {
                current = None;
                in_entry = false;
            }
            _ => {}
        }
        if current.is_none() {
            continue;
        }
        if !structural(op) && op != OP_FUNCTION {
            cost.insts += 1;
        }
        if op == OP_FUNCTION_CALL {
            let callee = operand(i, 3);
            cost.calls += 1;
            cost.dont_inline += u32::from(control.get(&callee).is_some_and(|c| c & DONT_INLINE != 0));
            let name = names.get(&callee).map_or("", String::as_str);
            cost.guard += u32::from(is_guard(name));
            cost.resolve += u32::from(name.starts_with("resolve_"));
            if in_entry {
                calls.push((i, callee));
            }
        }
        if !in_entry {
            continue;
        }
        match op {
            OP_LABEL => {
                block = i;
                labels.insert(operand(i, 1), i);
            }
            OP_LOOP_MERGE => loops.push((block, operand(i, 1))),
            _ => {}
        }
    }
    let ranges: Vec<(usize, usize)> =
        loops.iter().filter_map(|&(h, merge)| labels.get(&merge).filter(|&&m| m > h).map(|&m| (h, m))).collect();
    cost.loops = ranges.len() as u32;
    let innermost = |p: usize| {
        ranges.iter().enumerate().filter(|(_, r)| r.0 <= p && p < r.1).min_by_key(|(_, r)| r.1 - r.0).map(|(k, _)| k)
    };
    let mut per: Vec<(u32, u32)> = vec![(0, 0); ranges.len()];
    for &(p, callee) in &calls {
        if let Some(k) = innermost(p) {
            per[k].0 += 1;
            per[k].1 += u32::from(control.get(&callee).is_some_and(|c| c & DONT_INLINE != 0));
        }
    }
    if let Some((k, &(n, d))) = per.iter().enumerate().max_by_key(|(k, (n, _))| (*n, std::cmp::Reverse(ranges[*k].1 - ranges[*k].0))) {
        cost.loop_calls = n;
        cost.loop_dont_inline = d;
        let (h, m) = ranges[k];
        cost.loop_insts = (h..m).filter(|&p| innermost(p) == Some(k) && !structural(insts[p].0)).count() as u32;
    }
    Some(cost)
}

/// Little-endian bytes as words (`None` when the length is not a multiple of 4).
pub fn words(bytes: &[u8]) -> Option<Vec<u32>> {
    (bytes.len() % 4 == 0).then(|| bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(out: &mut Vec<u32>, code: u32, operands: &[u32]) {
        out.push(((operands.len() as u32 + 1) << 16) | code);
        out.extend_from_slice(operands);
    }

    fn name(out: &mut Vec<u32>, id: u32, s: &str) {
        let mut b = s.as_bytes().to_vec();
        b.push(0);
        while b.len() % 4 != 0 {
            b.push(0);
        }
        let mut operands = vec![id];
        operands.extend(b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        op(out, OP_NAME, &operands);
    }

    /// main: a loop (header 10, merge 13) holding a nested loop (header 11, merge 12) with
    /// three guard calls; one call in the outer loop, one outside; helper 3 is DontInline.
    fn module() -> Vec<u32> {
        let mut m = vec![MAGIC, 0x0001_0600, 0, 100, 0];
        op(&mut m, OP_ENTRY_POINT, &[5, 2, 0x6e69_616d, 0]);
        name(&mut m, 3, "guarded_load_1");
        name(&mut m, 4, "resolve_table_stride");
        // helper 3 (DontInline), helper 4 (Inline)
        op(&mut m, OP_FUNCTION, &[20, 3, DONT_INLINE, 21]);
        op(&mut m, OP_LABEL, &[30]);
        op(&mut m, 253, &[]); // OpReturn
        op(&mut m, OP_FUNCTION_END, &[]);
        op(&mut m, OP_FUNCTION, &[20, 4, 1, 21]);
        op(&mut m, OP_LABEL, &[31]);
        op(&mut m, 253, &[]);
        op(&mut m, OP_FUNCTION_END, &[]);
        // main
        op(&mut m, OP_FUNCTION, &[20, 2, 0, 21]);
        op(&mut m, OP_LABEL, &[9]);
        op(&mut m, OP_FUNCTION_CALL, &[20, 40, 4]);
        op(&mut m, 249, &[10]); // OpBranch
        op(&mut m, OP_LABEL, &[10]);
        op(&mut m, OP_LOOP_MERGE, &[13, 14, 0]);
        op(&mut m, OP_FUNCTION_CALL, &[20, 41, 4]);
        op(&mut m, 249, &[11]);
        op(&mut m, OP_LABEL, &[11]);
        op(&mut m, OP_LOOP_MERGE, &[12, 15, 0]);
        for id in 42..45 {
            op(&mut m, OP_FUNCTION_CALL, &[20, id, 3]);
        }
        op(&mut m, 249, &[15]);
        op(&mut m, OP_LABEL, &[15]);
        op(&mut m, 249, &[11]);
        op(&mut m, OP_LABEL, &[12]);
        op(&mut m, 249, &[14]);
        op(&mut m, OP_LABEL, &[14]);
        op(&mut m, 249, &[10]);
        op(&mut m, OP_LABEL, &[13]);
        op(&mut m, 253, &[]);
        op(&mut m, OP_FUNCTION_END, &[]);
        m
    }

    #[test]
    fn charges_calls_to_the_innermost_loop() {
        let m = module();
        let c = analyse(&m).unwrap();
        assert_eq!(c.functions, 3);
        assert_eq!(c.loops, 2);
        assert_eq!((c.calls, c.dont_inline, c.guard, c.resolve), (5, 3, 3, 2));
        assert_eq!((c.loop_calls, c.loop_dont_inline), (3, 3), "{c:?}");
        // Inner loop's own blocks: 3 calls + branch, then block 15's branch.
        assert_eq!(c.loop_insts, 5, "{c:?}");
        // 2 helpers x return + main: call, branch, call, branch, 3 calls, 4 branches, return.
        assert_eq!(c.insts, 2 + 12, "{c:?}");
        assert_eq!(c.bytes, m.len() as u64 * 4);
        let bytes: Vec<u8> = m.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(words(&bytes).unwrap(), m);
    }

    #[test]
    fn rejects_what_is_not_spirv() {
        assert!(analyse(&[1, 2, 3, 4, 5]).is_none());
        assert!(analyse(&[MAGIC, 0, 0, 0, 0, 0x0005_0001]).is_none(), "an instruction past the end");
        let c = analyse(&[MAGIC, 0, 0, 0, 0]).unwrap();
        assert_eq!((c.insts, c.loops, c.loop_calls), (0, 0, 0));
    }

    #[test]
    fn blood_matches_rust_on_edge_cases() {
        // Basic module with nested loops, guarded_, resolve_, DontInline.
        let m = module();
        assert_eq!(analyse(&m), analyse_rust(&m));

        // Forward call to a DontInline helper declared after main + ptr_check + renamed ID.
        let mut f = vec![MAGIC, 0x0001_0600, 0, 200, 0];
        op(&mut f, OP_ENTRY_POINT, &[5, 2, 0x6e69_616d, 0]);
        name(&mut f, 3, "ptr_check_bounds");
        name(&mut f, 4, "guarded_old");
        name(&mut f, 4, "unrelated_name"); // overwrites guard tag on id 4
        op(&mut f, OP_FUNCTION, &[20, 2, 0, 21]);
        op(&mut f, OP_LABEL, &[10]);
        op(&mut f, OP_FUNCTION_CALL, &[20, 30, 3]);
        op(&mut f, OP_FUNCTION_CALL, &[20, 31, 4]);
        op(&mut f, 253, &[]);
        op(&mut f, OP_FUNCTION_END, &[]);
        op(&mut f, OP_FUNCTION, &[20, 3, DONT_INLINE, 21]);
        op(&mut f, OP_LABEL, &[11]);
        op(&mut f, 253, &[]);
        op(&mut f, OP_FUNCTION_END, &[]);
        op(&mut f, OP_FUNCTION, &[20, 4, 0, 21]);
        op(&mut f, OP_LABEL, &[12]);
        op(&mut f, 253, &[]);
        op(&mut f, OP_FUNCTION_END, &[]);
        let got = analyse(&f).unwrap();
        let want = analyse_rust(&f).unwrap();
        assert_eq!(got, want);
        assert_eq!((got.calls, got.dont_inline, got.guard, got.resolve), (2, 1, 1, 0));

        // Fallback case: OpName after OpFunction still matches Rust.
        let mut late = vec![MAGIC, 0x0001_0600, 0, 50, 0];
        op(&mut late, OP_FUNCTION, &[20, 2, 0, 21]);
        op(&mut late, OP_LABEL, &[10]);
        op(&mut late, 253, &[]);
        op(&mut late, OP_FUNCTION_END, &[]);
        name(&mut late, 2, "guarded_late");
        assert_eq!(analyse(&late), analyse_rust(&late));
    }
}
