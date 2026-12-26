//! `VICTORY_LDS_READ_FIRST` (keyed; on by default, `=0` = old): a barrier between LDS reads and the write that follows
//! them. RDNA2 ISA: a wave's instructions are issued in order and each acts for all its lanes, so every lane of a
//! wave64 has read before one of them writes. Two host halves have no such order: `ShallowWaterSim:CS_Sweep`
//! (db62ef02e1c27e03) reads the cells of the rows above and below, then writes its own row, and lane 32 could read what
//! lane 16 had just written. `lds_barrier.rs` orders only what follows a write. The barrier stands right before the
//! write, or at the end of the last uniform block before a divergent one that writes; never in the state machine.

use victory_shader::ir::{Block, Program};

use super::{LdsAccess, lds_access};

fn enabled() -> bool {
    std::env::var_os("VICTORY_LDS_READ_FIRST").is_none_or(|v| v != "0")
}

#[derive(Default)]
pub(crate) struct ReadFirst {
    /// Per block: some path reaches it with an LDS read and no barrier since.
    read_in: Vec<bool>,
    /// Per block: a divergent successor writes LDS before the next uniform block or `s_barrier`.
    write_next: Vec<bool>,
    /// The same while the block is being emitted.
    pub(super) pending: bool,
}

impl ReadFirst {
    pub(super) fn analyze(ir: &Program, successors: &[Vec<usize>], uniform: &[bool]) -> Self {
        let n = ir.blocks.len();
        if !enabled() {
            return Self { read_in: vec![false; n], write_next: vec![false; n], pending: false };
        }
        let mut writes: Vec<bool> = ir.blocks.iter().map(writes_first).collect();
        let stops: Vec<bool> = ir.blocks.iter().map(|b| b.insts.iter().any(|i| i.name() == "s_barrier")).collect();
        let next = |writes: &[bool], b: usize| successors[b].iter().any(|&t| !uniform[t] && writes[t]);
        while let Some(b) = (0..n).find(|&b| !writes[b] && !stops[b] && next(&writes, b)) {
            writes[b] = true;
        }
        let write_next: Vec<bool> = (0..n).map(|b| next(&writes, b)).collect();
        let mut read_in = vec![false; n];
        let mut work: Vec<usize> = (0..n).collect();
        while let Some(b) = work.pop() {
            let pending = walk(&ir.blocks[b], read_in[b], uniform[b]).1;
            if !pending || (uniform[b] && write_next[b]) {
                continue;
            }
            for &t in &successors[b] {
                if !read_in[t] {
                    read_in[t] = true;
                    work.push(t);
                }
            }
        }
        Self { read_in, write_next, pending: false }
    }

    /// Whether uniform block `b` gets one of these barriers.
    pub(super) fn emits(&self, ir: &Program, b: usize) -> bool {
        let (inside, pending) = walk(&ir.blocks[b], self.read_in[b], true);
        inside || (pending && self.write_next[b])
    }

    pub(super) fn enter(&mut self, block: usize) {
        self.pending = self.read_in[block];
    }

    pub(super) fn read(&mut self) {
        self.pending = enabled();
    }

    pub(super) fn due_at_exit(&self, block: usize) -> bool {
        self.pending && self.write_next[block]
    }
}

/// Whether the block writes LDS before an `s_barrier` of its own.
fn writes_first(block: &Block) -> bool {
    let upto = block.insts.iter().take_while(|i| i.name() != "s_barrier");
    upto.filter_map(lds_access).any(|a| a != LdsAccess::Read)
}

/// Whether a write follows a read inside the block, and whether a read is unordered at its end.
fn walk(block: &Block, mut pending: bool, uniform: bool) -> (bool, bool) {
    let mut due = false;
    for inst in &block.insts {
        match lds_access(inst) {
            _ if inst.name() == "s_barrier" => pending = false,
            Some(LdsAccess::Read) => pending = true,
            Some(_) if pending && uniform => (due, pending) = (true, false),
            _ => {}
        }
    }
    (due, pending)
}
