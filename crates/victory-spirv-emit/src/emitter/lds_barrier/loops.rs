//! `VICTORY_LDS_LOOP_BARRIERS` (keyed; on by default, `=0` = old): the barriers of `lds_barrier.rs` also inside loops.
//!
//! RDNA2 ISA: a wave's instructions are issued in order and each acts for all its lanes, in a loop as anywhere.
//! `water_interaction_foam:CS_DisturbersContribution` (b8f16acbd84e672c, 8x8x1) goes over its tiles in a loop:
//! `ds_write` 0, a reduction, `ds_or` by lane 0, `ds_read` by all. Lane 32 could read what lane 0 had not written.
//!
//! A block in a loop may get a barrier where every invocation runs it equally often and in the same order: where the
//! exact plan may exchange words between the halves of a one-wave group, with a barrier of its own
//! (`lane_flow::control_uniform`), or
//! where nothing it is control dependent on differs in the workgroup (`barrier_flow`, which lets an `s_barrier` stay in
//! such a loop). Structured control flow only: the state machine parks a lane once a block, not once a trip.
//! A program that does not nest with these blocks emitted once is translated again without this rule
//! (`lds_no_skip::falling_back`), then with the old plan.

use victory_shader::ir::Program;
use victory_shader::native::NativeProgram;
use victory_shader::structure::Structured;

use super::super::lds_no_skip;

/// The blocks of `cycle` that may get a barrier. `uniform`: `lds_no_skip::uniform_blocks`.
pub(super) fn points(
    program: &NativeProgram, ir: &Program, st: &Structured, cycle: &[bool], uniform: &[bool],
) -> Vec<bool> {
    if !lds_no_skip::loops_wanted() || !cycle.contains(&true) {
        return vec![false; cycle.len()];
    }
    let exact = lds_no_skip::exact_points(program, ir, st);
    cycle.iter().enumerate().map(|(b, &c)| c && (uniform[b] || exact[b])).collect()
}
