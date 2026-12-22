//! Mask values that are one value: a web of phis and register copies with a single source
//! from outside holds that source, however the loops carry it round (redundant phi removal).

use super::*;
use crate::ir::{Block, EXEC};

/// What each phi or copy of a mask stands for, where it is one other value.
pub(super) fn same_masks(p: &Program) -> Map<Value, Value> {
    let mut from: Map<Value, Vec<Value>> = Map::default();
    for block in &p.blocks {
        for phi in &block.phis {
            if matches!(phi.reg, Reg::S(_)) {
                from.insert(phi.value, phi.args.clone());
            }
        }
        copies(block, &mut from);
    }
    let mut webs = Webs { from: &from, same: Map::default(), index: Map::default(), low: Map::default(), open: Vec::new(), next: 0 };
    let mut nodes: Vec<Value> = from.keys().copied().collect();
    nodes.sort_unstable();
    for v in nodes {
        webs.visit(v);
    }
    webs.same
}

/// Mask moves, and the old EXEC a `saveexec` puts in its destination.
fn copies(block: &Block, from: &mut Map<Value, Vec<Value>>) {
    for inst in &block.insts {
        let name = inst.name();
        let mov = matches!(name, "s_mov_b32" | "s_mov_b64");
        let save = name.contains("_saveexec_");
        if !mov && !save {
            continue;
        }
        let dwords = 1 + usize::from(name.ends_with("_b64"));
        let mut to: Vec<(Reg, Value)> =
            inst.writes.iter().copied().filter(|w| matches!(w.0, Reg::S(c) if !save || c & !1 != EXEC)).collect();
        let mut source: Vec<(Reg, Value)> = inst.reads[..inst.src_reads]
            .iter()
            .chain(if save { &inst.reads[inst.src_reads..] } else { &[] })
            .copied()
            .filter(|r| matches!(r.0, Reg::S(c) if !save || c & !1 == EXEC))
            .collect();
        to.sort_unstable();
        source.sort_unstable();
        source.dedup();
        if to.len() == dwords && source.len() == dwords {
            from.extend(to.iter().zip(&source).map(|(t, s)| (t.1, vec![s.1])));
        }
    }
}

/// Tarjan's strongly connected components over "takes its value from"; a component is
/// finished after everything it takes from.
struct Webs<'a> {
    from: &'a Map<Value, Vec<Value>>,
    same: Map<Value, Value>,
    index: Map<Value, usize>,
    low: Map<Value, usize>,
    open: Vec<Value>,
    next: usize,
}

impl Webs<'_> {
    fn visit(&mut self, root: Value) {
        if self.index.contains_key(&root) {
            return;
        }
        // (node, next operand) in place of recursion: the webs of a long shader are deep.
        let mut stack = vec![(root, 0)];
        self.enter(root);
        while let Some(&mut (v, ref mut n)) = stack.last_mut() {
            if let Some(&a) = self.from[&v].get(*n) {
                *n += 1;
                if !self.from.contains_key(&a) || self.same.contains_key(&a) {
                    continue;
                }
                match self.index.get(&a) {
                    None => {
                        self.enter(a);
                        stack.push((a, 0));
                    }
                    Some(&i) if self.open.contains(&a) => {
                        let low = self.low[&v].min(i);
                        self.low.insert(v, low);
                    }
                    Some(_) => {}
                }
                continue;
            }
            stack.pop();
            if let Some(&(up, _)) = stack.last() {
                let low = self.low[&up].min(self.low[&v]);
                self.low.insert(up, low);
            }
            if self.low[&v] == self.index[&v] {
                self.close(v);
            }
        }
    }

    fn enter(&mut self, v: Value) {
        self.index.insert(v, self.next);
        self.low.insert(v, self.next);
        self.next += 1;
        self.open.push(v);
    }

    fn close(&mut self, root: Value) {
        let at = self.open.iter().rposition(|&v| v == root).expect("open");
        let web: HashSet<Value> = self.open.split_off(at).into_iter().collect();
        let mut outside = web
            .iter()
            .flat_map(|v| &self.from[v])
            .filter(|a| !web.contains(a))
            .map(|a| self.same.get(a).copied().unwrap_or(*a));
        let Some(one) = outside.next() else { return };
        if outside.all(|a| a == one) {
            self.same.extend(web.iter().map(|&v| (v, one)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir;

    /// Whether every EXEC phi stands for one value, on two nested loops that save EXEC,
    /// narrow it and set `back`.
    fn one_mask(back: u32) -> bool {
        let words: [u32; 10] = [
            0x8A7E_7E02, // s_andn2_b32 exec_lo, s2, exec_lo
            0xBE9A_037E, // s_mov_b32 s26, exec_lo
            0xBE9B_037E, // s_mov_b32 s27, exec_lo
            0x877E_6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
            0xBEFE_031B, // s_mov_b32 exec_lo, s27
            0xBF85_FFFC, // s_cbranch_scc1 to the inner save
            back,
            0xBF85_FFF9, // s_cbranch_scc1 to the outer save
            0x7E0E_0305, // v_mov_b32 v7, v5
            0xBF81_0000,
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 256).expect("builds");
        let same = same_masks(&p);
        let exec: Vec<Value> =
            p.blocks.iter().flat_map(|b| &b.phis).filter(|f| f.reg == Reg::S(EXEC)).map(|f| f.value).collect();
        assert!(!exec.is_empty());
        exec.iter().all(|v| same.contains_key(v))
    }

    #[test]
    fn a_mask_carried_round_loops_is_the_one_that_went_in() {
        assert!(one_mask(0xBEFE_031A)); // s_mov_b32 exec_lo, s26
    }

    #[test]
    fn a_loop_that_sets_another_mask_keeps_its_joins() {
        assert!(!one_mask(0xBEFE_0302)); // s_mov_b32 exec_lo, s2
    }
}
