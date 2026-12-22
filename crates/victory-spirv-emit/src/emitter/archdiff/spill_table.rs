//! The user-data table of a spilled program (`victory_shader::spill`), laid for the reference.

use victory_isa_ref::Wave;
use victory_shader::native::NativeProgram;

/// Where a spilled program's user-data table is laid (`s0:s1` name it on the console; the
/// translation takes the same dwords from the root block, `victory_shader::spill`).
const SPILL_TABLE: u64 = 0;

pub(super) fn lay_spilled_table(program: &NativeProgram, wave: &mut Wave) {
    wave.sgpr[0] = SPILL_TABLE as u32;
    wave.sgpr[1] = (SPILL_TABLE >> 32) as u32;
    super::fake::OVERLAY.with(|o| {
        let mut o = o.borrow_mut();
        o.clear();
        for e in &program.layout {
            if u32::from(e.user_data) < 16 {
                continue;
            }
            let first = program.stage.user_sgpr(e.user_data) as usize;
            for k in 0..e.sgprs {
                let at = SPILL_TABLE + u64::from(4 * (u32::from(e.user_data) + k - 16));
                if let Some(&word) = wave.sgpr.get(first + k as usize) {
                    o.insert(super::fake::data_key(at), word);
                }
            }
        }
    });
}
