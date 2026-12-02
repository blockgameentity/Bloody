//! Diagnostics the emitter logs about a program it is translating: none of
//! them changes the module, they name the programs a reader should look at.

use super::Emitter;
use crate::module::Stage;

impl<'a> Emitter<'a> {
    /// Names a module whose condition is read but never written.
    ///
    /// `Reg::Scc` is the emitter's only `bool` register, and a module that
    /// reads it without ever storing it hands the driver `undef` at every
    /// branch that tests it -- which is a loop that may or may not reach its
    /// body. Measured: the vertex program whose draws paint this title's frame
    /// tests `%50` twice (`%119 = %50 ? 2 : 1`, `%199 = %50 ? 4 : 3`) and no
    /// instruction stores it, so whether the fetch case runs is the driver's
    /// choice. Naming the programs it happens in is what turns a black frame
    /// into a list of modules to fix.
    pub(super) fn say_unwritten_conditions(&self) {
        use std::sync::atomic::{AtomicU64, Ordering};
        let mut reads = 0usize;
        let mut writes = 0usize;
        for block in &self.ir.blocks {
            for inst in &block.insts {
                for (reg, _) in &inst.reads {
                    if *reg == victory_shader::ir::Reg::Scc {
                        reads += 1;
                    }
                }
                for (reg, _) in &inst.writes {
                    if *reg == victory_shader::ir::Reg::Scc {
                        writes += 1;
                    }
                }
            }
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        let at = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if reads > 0 && writes == 0 {
            if at < 16 {
                tracing::warn!(
                    stage = ?self.program.stage,
                    reads,
                    blocks = self.ir.blocks.len(),
                    "a program reads SCC and nothing writes it: every test on it is undef"
                );
            }
            return;
        }
        if at <= 4 {
            tracing::info!(
                stage = ?self.program.stage,
                reads,
                writes,
                blocks = self.ir.blocks.len(),
                "SCC in a program"
            );
        }
    }

    /// Dumps every instruction that reads or writes registers `v0..v7`, for
    /// the first vertex program of a run.
    ///
    /// A vertex shader's clip position comes out of `v0..v7`, and a black frame
    /// with a sound pipeline can only be that arithmetic. The IR has each
    /// instruction's name, registers, writes and machine offset, so this is a
    /// read of what the title's own code does between the fetch and `exp pos`
    /// rather than a guess at it.
    pub(super) fn dump_position_program(&self) {
        use std::sync::atomic::{AtomicBool, Ordering};
        static SAID: AtomicBool = AtomicBool::new(false);
        if self.stage() != Stage::Vertex || SAID.swap(true, Ordering::Relaxed) {
            return;
        }
        for (at, block) in self.ir.blocks.iter().enumerate() {
            for inst in &block.insts {
                let touches = |reg: &victory_shader::ir::Reg| match reg {
                    victory_shader::ir::Reg::V(n) => *n < 8,
                    _ => false,
                };
                let writes = inst.writes.iter().any(|(reg, _)| touches(reg));
                let reads = inst.reads.iter().any(|(reg, _)| touches(reg));
                if writes || reads {
                    // The words too, so a line can be decoded by hand when
                    // the reader's summary is what is in doubt: `v_mov_b32
                    // v0, v0` cannot be a real instruction, and its two dwords
                    // are what settles what it is.
                    let words: Vec<String> = inst
                        .machine
                        .words
                        .iter()
                        .map(|w| format!("{w:08x}"))
                        .collect();
                    tracing::info!(
                        block = at,
                        at = format_args!("{:#x}", inst.machine.offset),
                        name = inst.name(),
                        words = ?words,
                        writes = ?inst.writes.iter().map(|(r, _)| *r).collect::<Vec<_>>(),
                        reads = ?inst.reads.iter().map(|(r, _)| *r).collect::<Vec<_>>(),
                        "position program"
                    );
                }
            }
        }
    }
}
