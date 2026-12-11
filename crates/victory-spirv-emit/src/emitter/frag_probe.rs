//! `VICTORY_FRAGMENT_PROBE=<offset>:<vgpr>[,<vgpr>x3]`: what a pixel program held at one instruction.
//!
//! In a pixel program `VICTORY_FRAGMENT_TEST_ONLY` names (required: a probe in every program
//! of a frame says nothing), colour target 0 exports the four VGPRs from `v<vgpr>` on, their
//! bits read as `f32`, as they stood right after the instruction at byte `<offset>` (hex, the
//! offsets `victory shader-info --disasm` prints) ran, in place of the computed colour.
//! A pixel where that instruction never ran keeps `(-1, -1, -1, -1)`, which `passes.md`
//! counts in its `neg` column. The question it answers is which input of a lighting program
//! is zero: probe an `image_sample`'s destination, then a product, without a CPU model of the
//! whole draw.

use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::Emitter;
use victory_shader::ir::Reg;

/// `(offset, four vgprs)` of `VICTORY_FRAGMENT_PROBE=<offset>:<v>[,<v>,<v>,<v>]`: one
/// register means it and the three after it, a list names each channel.
pub(crate) fn wanted() -> Option<(usize, [u8; 4])> {
    let v = std::env::var("VICTORY_FRAGMENT_PROBE").ok()?;
    parse(&v)
}

fn parse(v: &str) -> Option<(usize, [u8; 4])> {
    let (at, regs) = v.split_once(':')?;
    let at = usize::from_str_radix(at.trim().trim_start_matches("0x"), 16).ok()?;
    let list: Vec<u8> = regs
        .split(',')
        .map(|r| r.trim().trim_start_matches('v').parse().ok())
        .collect::<Option<_>>()?;
    let regs = match list[..] {
        [r] => [r, r.wrapping_add(1), r.wrapping_add(2), r.wrapping_add(3)],
        [a, b, c, d] => [a, b, c, d],
        _ => return None,
    };
    Some((at, regs))
}

/// Whether this program is the one `VICTORY_FRAGMENT_TEST_ONLY` names.
fn chosen() -> bool {
    let Ok(list) = std::env::var("VICTORY_FRAGMENT_TEST_ONLY") else { return false };
    let program = victory_shader::emit::program();
    !program.is_empty() && list.split(',').any(|h| !h.trim().is_empty() && program.starts_with(h.trim()))
}

impl Emitter<'_> {
    /// The probe's private `vec4`, made on first use with `(-1, -1, -1, -1)`.
    fn probe_variable(&mut self, b: &mut Builder) -> Id {
        if let Some(v) = self.frag_probe {
            return v;
        }
        let neg = b.constant_f32(-1.0);
        let init = b.constant_composite(self.types.f32_4, &[neg, neg, neg, neg]);
        let v = b.variable(self.types.f32_4, StorageClass::Private, Some(init));
        self.frag_probe = Some(v);
        v
    }

    /// After `inst`: keep its four VGPRs when it is the probed instruction.
    pub(crate) fn probe_after(&mut self, b: &mut Builder, inst: &Inst) {
        let Some((at, regs)) = wanted() else { return };
        if inst.machine.offset != at || self.stage() != crate::module::Stage::Pixel || !chosen() {
            return;
        }
        let parts: Vec<Id> = regs
            .iter()
            .map(|&r| {
                let bits = self.load_reg_i32(b, Reg::V(r));
                b.bitcast(self.types.f32_, bits)
            })
            .collect();
        let vec = b.composite_construct(self.types.f32_4, &parts);
        let var = self.probe_variable(b);
        b.store(var, vec);
    }

    /// The value colour target 0 exports instead of the program's own, when probed.
    pub(crate) fn probe_export(&mut self, b: &mut Builder) -> Option<Id> {
        wanted()?;
        if self.stage() != crate::module::Stage::Pixel || !chosen() {
            return None;
        }
        let var = self.probe_variable(b);
        Some(b.load(self.types.f32_4, var))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn parses_a_run_and_a_list() {
        assert_eq!(super::parse("0x4e18:v5"), Some((0x4e18, [5, 6, 7, 8])));
        assert_eq!(super::parse("60:8"), Some((0x60, [8, 9, 10, 11])));
        assert_eq!(super::parse("4e18:v5,v10,v7,v2"), Some((0x4e18, [5, 10, 7, 2])));
        assert_eq!(super::parse("4e18:v5,v10"), None);
        assert_eq!(super::parse("zz:1"), None);
    }
}
