//! `VICTORY_LOOP_LIMIT_COUNT=1`: which shaders leave a loop at `VICTORY_LOOP_LIMIT`.
//!
//! A structured loop's back edge (`flow.rs`, `Target::LoopContinue`) is bounded: a lane that takes more
//! than the per-loop or the cumulative number of back edges leaves the loop. That is the signature of an
//! exit condition the translation got wrong (the old `s_cmpk` bug, the split-wave `v_readfirstlane` of
//! `readfirst_mov.rs`): the card spends 65,535 trips where the console spends two. With the switch on, a
//! lane that leaves that way adds one to word [`WORD`] of its program's bucket in the mesh probe's counter
//! buffer (`victory_vulkan::mesh_probe`, address in parameter slot 61; null counts nothing), and the host
//! logs `loop limit hit: <program> N` once a second. Off (default) emits nothing. Translation-keyed: a
//! module made with it on is another module.

use super::Emitter;
use super::mesh_probe::Word;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

/// The word of the program's bucket the hits are counted in (`victory_vulkan::mesh_probe::LOOP_LIMIT_WORD`).
pub const WORD: u32 = 192;

/// `VICTORY_LOOP_LIMIT_COUNT=1`.
pub fn enabled() -> bool {
    std::env::var_os("VICTORY_LOOP_LIMIT_COUNT").is_some_and(|v| v == "1")
}

impl Emitter<'_> {
    /// Counts this lane's leaving a loop at its bound, when `over` (a bool) is true; one `if` in the
    /// loop's continue block, ahead of the branch that leaves.
    pub(crate) fn count_loop_limit(&mut self, b: &mut Builder, over: Id, header: usize) {
        if !enabled() {
            return;
        }
        // Words 193..195 split the hits by loop: the loop's rank among this program's bounded loops by
        // console offset (rank 2 and up share word 195); the mapping is logged at translation.
        let mut heads: Vec<usize> = self.loop_steps.keys().copied().collect();
        let off = |h: usize| self.ir.blocks.get(h).map_or(u32::MAX as _, |b| b.offset);
        heads.sort_by_key(|h| off(*h));
        let rank = heads.iter().position(|h| *h == header).unwrap_or(0);
        let own = WORD + 1 + (rank as u32).min(2);
        tracing::info!(program = %victory_shader::emit::program(), loop_offset = format_args!("{:#x}", off(header)), rank, word = own, "loop limit counter: this loop adds to the word");
        self.mesh_probe_if(b, over, |b, e| {
            let one = b.constant_u32(1);
            e.mesh_probe_add(b, &[(Word::At(WORD), one), (Word::At(own), one)]);
        });
    }
}
