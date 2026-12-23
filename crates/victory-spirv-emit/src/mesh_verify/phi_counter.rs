//! A loop counter held in `OpPhi`s (`mesh_verify::rules::loop_bounded`): what
//! the late variable promotion leaves of `n = load; n += 1; store n`.

use std::collections::HashSet;

use victory_spirv::ops::Op;

use super::graph::{Func, is, reach_without};
use super::rules::{const_of, def};
use super::taint::Module;

/// Is `add` = `p + k` (constant `1 <= k <= 2^16`) with `p` a phi of header `h`
/// that is 0 on every edge from outside the loop and, on every back edge, the
/// `add` of this same trip? Then the value tested grows on every trip.
///
/// A back edge may reach `add` through further phis. Each must lie under `h`
/// (else its value could be one of an earlier trip), and no phi may be met
/// twice on one path: that is a path which keeps an old count.
pub(super) fn counts(m: &Module, f: &Func, h: usize, in_loop: &[bool], add: u32) -> bool {
    let Some(sum) = def(m, add).filter(|i| is(i, Op::IAdd)) else { return false };
    let o = sum.operands();
    let step = |k: u32| const_of(m, k).is_some_and(|k| (1..=1 << 16).contains(&k));
    let p = match (step(o[2]), step(o[3])) {
        (false, true) => o[2],
        (true, false) => o[3],
        _ => return false,
    };
    let outside = reach_without(&f.blocks, h);
    let under = |b: usize| b == h || !outside[b];
    let web = Web { m, f, in_loop, add, under: &under };
    block_of(m, f, p) == Some(h) && block_of(m, f, add).is_some_and(under) && web.fresh(p, &mut HashSet::new())
}

struct Web<'a, 'b> {
    m: &'a Module<'b>,
    f: &'a Func<'b>,
    in_loop: &'a [bool],
    add: u32,
    under: &'a dyn Fn(usize) -> bool,
}

impl Web<'_, '_> {
    /// Every value phi `p` can take is this trip's `add`, or 0 on entry.
    fn fresh(&self, p: u32, path: &mut HashSet<u32>) -> bool {
        let Some(phi) = def(self.m, p).filter(|i| is(i, Op::Phi)) else { return false };
        if !block_of(self.m, self.f, p).is_some_and(self.under) || !path.insert(p) {
            return false;
        }
        let ok = phi.operands()[2..].chunks(2).all(|c| {
            let Some(from) = self.f.blocks.iter().position(|b| b.label == c[1]) else { return false };
            if self.in_loop[from] {
                c[0] == self.add || self.fresh(c[0], path)
            } else {
                const_of(self.m, c[0]) == Some(0)
            }
        });
        path.remove(&p);
        ok
    }
}

/// The block that defines `id`.
fn block_of(m: &Module, f: &Func, id: u32) -> Option<usize> {
    let d = def(m, id)?;
    f.blocks.iter().position(|b| f.ins[b.first..b.end].iter().any(|i| i.op == d.op && i.operands() == d.operands()))
}
