//! The register state of one wave: the files, and the three special registers
//! the integer instructions touch.
//!
//! A wave is [`WAVE_LANES`] (64) lanes wide here. On GFX10 a wave is 32 or 64
//! lanes; a wave32 instruction simply never has a bit set above lane 31, and
//! nothing in this crate assumes otherwise, so one width covers both.
//!
//! The special registers:
//!
//! - **EXEC**: one bit per lane; a lane whose bit is clear does not execute.
//!   Scalar instructions run regardless of it, vector instructions write only
//!   the lanes it selects.
//! - **SCC**: one bit, set by the scalar compares and by the scalar add/sub
//!   carry and borrow.
//! - **VCC**: one bit per lane, set by `v_cmp_*`. It is also a source for
//!   `v_cndmask_b32`.

/// Lanes in a wave (the widest one GFX10 has).
pub const WAVE_LANES: usize = 64;

/// One 32-bit value per lane: a VGPR, or a per-lane result.
pub type Lanes = [u32; WAVE_LANES];

/// One bit per lane: EXEC, VCC, or a compare result.
pub type Mask = u64;

/// The SGPR file: 102 usable scalars plus the VCC pair and the null register.
pub const SGPR_COUNT: usize = 128;

/// The VGPR file: 256 registers, each one value per lane.
pub const VGPR_COUNT: usize = 256;

/// Every lane active.
pub const ALL_LANES: Mask = u64::MAX;

/// The register state of one wave.
///
/// `run_one` does not need it — it takes the operand values directly — but a
/// caller running more than one instruction keeps one of these between them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wave {
    /// The scalar file. `sgpr[0]` is the constant zero, as on the hardware.
    pub sgpr: [u32; SGPR_COUNT],
    /// The vector file, one 32-bit value per lane per register.
    pub vgpr: [Lanes; VGPR_COUNT],
    /// The scalar condition code.
    pub scc: bool,
    /// Per-lane compare results.
    pub vcc: Mask,
    /// Which lanes are executing.
    pub exec: Mask,
}

impl Wave {
    /// A wave with every register zero and every lane active.
    pub fn new() -> Self {
        Wave {
            sgpr: [0; SGPR_COUNT],
            vgpr: [[0; WAVE_LANES]; VGPR_COUNT],
            scc: false,
            vcc: 0,
            exec: ALL_LANES,
        }
    }

    /// A lane's value of one VGPR.
    pub fn vgpr(&self, reg: usize, lane: usize) -> u32 {
        self.vgpr[reg][lane]
    }
}

impl Default for Wave {
    fn default() -> Self {
        Wave::new()
    }
}
