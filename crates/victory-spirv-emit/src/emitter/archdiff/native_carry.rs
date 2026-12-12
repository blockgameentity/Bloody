//! The reference's carry-outs: a VOP3b lane mask (`v_add_co_u32` and kin, `v_mad_u64_u32`) is
//! written whole, 0 in the lanes EXEC leaves out, as a compare's is (`Dest::Vcc` in `native.rs`).
//! `victory-isa-ref::run_wave` keeps the carry-in mask's bits there (the wave's VCC, or the
//! `_co_ci_` form's third source), which made the reference write another register's bits into
//! the inactive lanes of `s[n:n+1]`. `ARCHDIFF_CARRY_KEEP=1` = old.
//!
//! `v_mad_u64_u32` has no rule in `victory-isa-ref`: `D.u64 = S0.u32 * S1.u32 + S2.u64`, the
//! carry out of the 64-bit add to the lane mask. (`v_mad_i64_i32` stays without one: which carry
//! the signed form reports is not settled here.)

use victory_shader::gfx10::Fields;

use super::native::Native;

impl Native<'_> {
    /// The lanes a carry-out mask keeps: EXEC (all lanes with `ARCHDIFF_CARRY_KEEP=1`).
    pub(super) fn carry_lanes(&self) -> u64 {
        if std::env::var_os("ARCHDIFF_CARRY_KEEP").is_some() { u64::MAX } else { self.wave.exec }
    }

    /// `v_mad_u64_u32`; `Ok(false)` for any other instruction.
    pub(super) fn mad64(&mut self, name: &str, f: &Fields) -> Result<bool, String> {
        if name != "v_mad_u64_u32" {
            return Ok(false);
        }
        let Fields::Valu(v) = f else { return Err(format!("ref: {name} form")) };
        let (Some(d), [s0, s1, s2]) = (v.dst, v.src.as_slice()) else { return Err(format!("ref: {name} form")) };
        if v.neg != 0 || v.clamp || v.omod != 0 || v.dpp.is_some() || v.sdwa.is_some() {
            return Err(format!("ref: modifier on {name}"));
        }
        let mut carry = 0u64;
        self.per_lane(|n| {
            if n.wave.exec >> n.lane & 1 == 0 {
                return Ok(());
            }
            let (a, b, c) = (u64::from(n.read(s0)?), u64::from(n.read(s1)?), n.read64(s2)?);
            let (sum, over) = (a * b).overflowing_add(c);
            carry |= u64::from(over) << n.lane;
            n.write64(&d, sum)
        })?;
        if let Some(c) = v.carry {
            let lanes = self.carry_lanes();
            self.write_mask(&c, carry & lanes)?;
        }
        Ok(true)
    }
}
