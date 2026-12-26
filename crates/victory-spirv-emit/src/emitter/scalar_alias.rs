//! Scalar loads whose word the two host halves of a console wave may read differently.
//!
//! The console's wave made one `s_load` / `s_buffer_load`; here each host subgroup makes its own. A store of the
//! same program between the two (the faster half's) gives the halves different words, and a branch on the word
//! sends them different ways: a barrier behind it hangs the card. Descriptors do not tell two addresses apart
//! (two table slots may name one buffer), so any store counts, as in `lds_barrier/tile_loop.rs`.
//!
//! What keeps a load clean is order: no store can run before it, and an `s_barrier` stands on every way from it to
//! a store. A half behind that barrier knows that the other one has loaded. (A program whose `s_barrier` only some
//! lanes reach is the state machine's, which lets no lane past before the others arrive or end.)
//! Not covered: a store of another workgroup or an overlapping dispatch.

use victory_shader::ir::{Inst, Program};

/// Whether `inst` is a scalar memory load.
pub(super) fn is_scalar_load(inst: &Inst) -> bool {
    let name = inst.name();
    name.starts_with("s_load") || name.starts_with("s_buffer_load")
}

/// Whether `inst` writes memory a scalar load can read (LDS it cannot).
pub(super) fn is_memory_store(inst: &Inst) -> bool {
    let name = inst.name();
    !name.starts_with("ds_") && (name.contains("_store") || name.contains("_atomic"))
}

/// The scalar loads of a program that a store of the same program can fall between.
pub(super) struct Reloads {
    /// Per block: a store may have run before it starts.
    before: Vec<bool>,
    /// Per block: from its start, some way reaches a store before an `s_barrier`.
    ahead: Vec<bool>,
}

impl Reloads {
    pub(super) fn of(p: &Program, succ: &[Vec<usize>]) -> Self {
        let n = p.blocks.len();
        let mut before = vec![false; n];
        let mut work: Vec<usize> = (0..n).filter(|&b| p.blocks[b].insts.iter().any(is_memory_store)).collect();
        while let Some(b) = work.pop() {
            for &t in &succ[b] {
                if !std::mem::replace(&mut before[t], true) {
                    work.push(t);
                }
            }
        }
        let mut ahead = vec![false; n];
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..n).rev() {
                if !ahead[b] && reaches_store(&p.blocks[b].insts, &succ[b], &ahead) {
                    ahead[b] = true;
                    changed = true;
                }
            }
        }
        Self { before, ahead }
    }

    /// Whether instruction `k` of block `b` is a scalar load the halves may see different memory in.
    pub(super) fn may_differ(&self, p: &Program, succ: &[Vec<usize>], b: usize, k: usize) -> bool {
        let insts = &p.blocks[b].insts;
        is_scalar_load(&insts[k])
            && (self.before[b]
                || insts[..k].iter().any(is_memory_store)
                || reaches_store(&insts[k + 1..], &succ[b], &self.ahead))
    }
}

/// Whether a store comes before any `s_barrier` in `insts`, or on some way on from there.
fn reaches_store(insts: &[Inst], succ: &[usize], ahead: &[bool]) -> bool {
    match insts.iter().find(|i| is_memory_store(i) || i.name() == "s_barrier") {
        Some(first) => is_memory_store(first),
        None => succ.iter().any(|&t| ahead[t]),
    }
}
