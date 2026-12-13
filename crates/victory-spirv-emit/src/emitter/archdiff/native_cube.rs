//! The reference's `v_cubeid_f32` / `v_cubesc_f32` / `v_cubetc_f32` / `v_cubema_f32` (the ISA's
//! `if`/`else if` order: Z, then Y, then X; a NaN compares false and falls through to X). Without
//! it these were tainted zeros, and `rcp(cubema)` of a zero poisoned a cube-map path with NaN.

use victory_shader::gfx10::{Operand, Valu};

use super::native::Native;

pub(super) const CUBE: &[&str] = &["v_cubeid_f32", "v_cubesc_f32", "v_cubetc_f32", "v_cubema_f32"];

/// `(id, sc, tc, ma)` of the direction `(x, y, z)`.
pub(super) fn cube(x: f32, y: f32, z: f32) -> (f32, f32, f32, f32) {
    let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
    if az >= ax && az >= ay {
        (if z < 0.0 { 5.0 } else { 4.0 }, if z < 0.0 { -x } else { x }, -y, 2.0 * z)
    } else if ay >= ax && ay >= az {
        (if y < 0.0 { 3.0 } else { 2.0 }, x, if y < 0.0 { -z } else { z }, 2.0 * y)
    } else {
        (if x < 0.0 { 1.0 } else { 0.0 }, if x < 0.0 { z } else { -z }, -y, 2.0 * x)
    }
}

impl Native<'_> {
    /// One of [`CUBE`] for the executing lane; `Ok(false)` when a modifier is on it (left opaque).
    pub(super) fn cube_lane(&mut self, name: &str, v: &Valu) -> Result<bool, String> {
        if !CUBE.contains(&name) || v.dpp.is_some() || v.sdwa.is_some() || v.omod != 0 || v.clamp || v.src.len() < 3 {
            return Ok(false);
        }
        let Some(dst @ Operand::Vector { .. }) = v.dst else { return Ok(false) };
        self.tainting = v.src[..3].iter().any(|s| self.tainted(s));
        if self.wave.exec >> self.lane & 1 == 0 {
            return Ok(true);
        }
        let mut s = [0.0f32; 3];
        for (k, o) in v.src[..3].iter().enumerate() {
            let mut w = self.read(o)?;
            if v.abs >> k & 1 != 0 {
                w &= 0x7fff_ffff;
            }
            if v.neg >> k & 1 != 0 {
                w ^= 0x8000_0000;
            }
            s[k] = f32::from_bits(w);
        }
        let (id, sc, tc, ma) = cube(s[0], s[1], s[2]);
        let r = match name {
            "v_cubeid_f32" => id,
            "v_cubesc_f32" => sc,
            "v_cubetc_f32" => tc,
            _ => ma,
        };
        self.write32(&dst, r.to_bits())?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::cube;

    #[test]
    fn faces_follow_the_isa_table() {
        assert_eq!(cube(0.1, 0.2, 3.0), (4.0, 0.1, -0.2, 6.0));
        assert_eq!(cube(0.1, 0.2, -3.0), (5.0, -0.1, -0.2, -6.0));
        assert_eq!(cube(0.1, -4.0, 1.0), (3.0, 0.1, -1.0, -8.0));
        assert_eq!(cube(-5.0, 1.0, 2.0), (1.0, 2.0, -1.0, -10.0));
        // A tie goes to Z, then Y; a NaN falls through to X.
        assert_eq!(cube(1.0, 1.0, 1.0).0, 4.0);
        assert_eq!(cube(1.0, 1.0, 0.5).0, 2.0);
        assert_eq!(cube(f32::NAN, 1.0, 1.0).0, 0.0);
    }
}
