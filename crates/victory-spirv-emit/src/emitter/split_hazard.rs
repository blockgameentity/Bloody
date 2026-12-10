//! Split-wave hazards: where a console wave64 run as two 32-lane host
//! subgroups can compute a different answer than the console, with no error.
//!
//! Recorded per construct while emitting (`Emitter::split_hazard`):
//! * `readfirstlane`: `v_readfirstlane_b32` of a VGPR is a broadcast over the
//!   host subgroup, so the upper half reads its own first lane, not the wave's;
//!   harmless when the value is the same in every active lane
//!   ([`super::split_uniform`]);
//! * `readlane`: `v_readlane_b32` reads a lane of the own subgroup (a lane past
//!   the host wave is answered 0);
//! * `lane-count`: a population count, prefix count (`v_mbcnt` of a mask) or
//!   first-set-bit of a lane mask, which counts one host subgroup's lanes only.
//!
//! Each is collected for a census ([`collect`]); `VICTORY_SPLIT_STRICT=1`
//! refuses a program with a hazard that is not provably wave-uniform, by name.

use std::cell::RefCell;

use super::Emitter;
use crate::Error;

/// One hazard: where, what, and whether its operand is provably wave-uniform.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitHazard {
    pub offset: usize,
    pub kind: &'static str,
    pub uniform: bool,
    /// The instruction and the chain defining its first VGPR operand (census only).
    pub detail: String,
}

thread_local! {
    static SEEN: RefCell<Option<Vec<SplitHazard>>> = const { RefCell::new(None) };
}

/// Runs `f` (a translation) and returns what it recorded.
pub fn collect<T>(f: impl FnOnce() -> T) -> (T, Vec<SplitHazard>) {
    let old = SEEN.with(|s| s.borrow_mut().replace(Vec::new()));
    let out = f();
    let seen = SEEN.with(|s| std::mem::replace(&mut *s.borrow_mut(), old)).unwrap_or_default();
    (out, seen)
}

/// `VICTORY_SPLIT_STRICT=1`: a hazard that is not provably uniform refuses the program.
pub(crate) fn strict() -> bool {
    std::env::var_os("VICTORY_SPLIT_STRICT").is_some_and(|v| v == "1")
}

impl Emitter<'_> {
    /// Records a hazard of `kind` at the instruction being emitted; refuses it
    /// under [`strict`] unless `uniform`.
    pub(crate) fn split_hazard(&mut self, kind: &'static str, uniform: bool) {
        if !self.split_wave() {
            return;
        }
        let offset = self.hazard_at;
        if SEEN.with(|s| s.borrow().is_some()) {
            let detail = if uniform { String::new() } else { self.def_chain(offset) };
            SEEN.with(|s| {
                if let Some(v) = s.borrow_mut().as_mut() {
                    v.push(SplitHazard { offset, kind, uniform, detail });
                }
            });
        }
        if !uniform && strict() && self.gap.is_none() {
            let what = match kind {
                "readfirstlane" => "a split-wave v_readfirstlane_b32 of a lane-varying value (VICTORY_SPLIT_STRICT)",
                "readlane" => "a split-wave v_readlane_b32 (VICTORY_SPLIT_STRICT)",
                _ => "a split-wave lane count over one host subgroup (VICTORY_SPLIT_STRICT)",
            };
            self.gap = Some(Error::Unsupported { offset, what });
        }
    }

    /// `inst <- def of its first VGPR read <- ...`, three deep.
    fn def_chain(&self, offset: usize) -> String {
        use victory_shader::ir::{Inst, Reg};
        let insts: Vec<&Inst> = self.ir.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        let wave64 = self.ir.wave64;
        let Some(mut at) = insts.iter().find(|i| i.machine.offset == offset).copied() else { return String::new() };
        let mut out = format!("{:#x} {}", at.machine.offset, at.machine.text(wave64));
        // `ARCHDIFF_CONTEXT=n`: the n instructions before it too (census reading aid).
        let context = std::env::var("ARCHDIFF_CONTEXT").ok().and_then(|n| n.parse::<usize>().ok()).unwrap_or(0);
        if let Some(k) = insts.iter().position(|i| i.machine.offset == offset) {
            for i in &insts[k.saturating_sub(context)..k] {
                out.push_str(&format!("\n          {:#x} {}", i.machine.offset, i.machine.text(wave64)));
            }
        }
        for _ in 0..3 {
            let Some((_, value)) = at.reads.iter().find(|(r, _)| matches!(r, Reg::V(_))) else { break };
            let Some(def) = insts.iter().find(|i| i.writes.iter().any(|(_, v)| v == value)).copied() else {
                out.push_str(" <- (input or phi)");
                break;
            };
            out.push_str(&format!(" <- {:#x} {}", def.machine.offset, def.machine.text(wave64)));
            at = def;
        }
        out
    }

    /// Whether operand `op` of `inst` is the same in every active lane.
    pub(crate) fn wave_uniform(&mut self, inst: &victory_shader::ir::Inst, op: &victory_shader::gfx10::Operand) -> bool {
        let (ir, io) = (self.ir, self.io);
        self.split_uniform.get_or_init(|| super::split_uniform::Uniform::analyze(ir, io)).is_uniform(inst, op)
    }
}
