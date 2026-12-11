//! Which render target a pixel program's `exp mrt<n>` writes.
//!
//! The console compiler numbers colour exports among the targets a program
//! writes, not by `SV_Target` index: a decal writing `SV_Target0` and
//! `SV_Target2` exports `mrt0` and `mrt1`, and the pipeline's
//! `SPI_SHADER_COL_FORMAT` (ZERO for target 1) steers `mrt1` to target 2.
//! 221 of the title's pixel programs do this (all `PS_DecorationBlend_*`
//! variants, `examples/mrt_census.rs`). The container's `PSV0` part lists the
//! declared indices, so each `mrt<k>` becomes the k-th declared target.

use super::{Io, Target};

/// `DXIL::SemanticKind` of `SV_Target`.
const TARGET: u8 = 16;

impl Io {
    /// Sets the container's `PSV0` part and renumbers colour exports to the
    /// `SV_Target` indices it declares (see the module notes). Nothing is
    /// renumbered without a part, or when the declared indices do not cover
    /// every compacted export.
    pub fn set_psv(&mut self, psv: Option<std::sync::Arc<crate::psv::Psv>>) {
        if let Some(p) = &psv {
            let mut declared: Vec<u32> = p.outputs.iter().filter(|e| e.semantic_kind == TARGET).map(|e| e.semantic_index).collect();
            declared.sort_unstable();
            declared.dedup();
            let compacted = declared.iter().enumerate().any(|(k, &d)| k as u32 != d);
            let covered = self.exports.iter().all(|e| match e.target {
                Target::Color(k) => usize::from(k) < declared.len() && declared[usize::from(k)] < 8,
                _ => true,
            });
            if compacted && covered {
                for e in &mut self.exports {
                    if let Target::Color(k) = e.target {
                        e.target = Target::Color(declared[usize::from(k)] as u8);
                    }
                }
            }
        }
        self.psv = psv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::Export;
    use crate::psv::{Psv, PsvElement};

    fn target(index: u32) -> PsvElement {
        PsvElement {
            name: "SV_Target".into(),
            semantic_index: index,
            rows: 1,
            start_row: index as u8,
            cols: 4,
            start_col: 0,
            allocated: true,
            semantic_kind: TARGET,
            component: crate::psv::PsvComponent::F32,
            interp: crate::psv::PsvInterp::Undefined,
            dynamic_mask: 0,
            stream: 0,
        }
    }

    fn io_with(mrts: &[u8]) -> Io {
        Io {
            exports: mrts
                .iter()
                .map(|&k| Export {
                    site: (0, 0),
                    target: Target::Color(k),
                    values: [None; 4],
                    compressed: false,
                    done: false,
                })
                .collect(),
            ..Io::default()
        }
    }

    fn colours(io: &Io) -> Vec<u8> {
        io.exports.iter().filter_map(|e| if let Target::Color(c) = e.target { Some(c) } else { None }).collect()
    }

    #[test]
    fn a_decal_writing_targets_0_and_2_exports_mrt1_to_target_2() {
        let mut io = io_with(&[0, 1]);
        io.set_psv(Some(std::sync::Arc::new(Psv { outputs: vec![target(0), target(2)], ..Psv::default() })));
        assert_eq!(colours(&io), [0, 2]);
    }

    #[test]
    fn contiguous_targets_and_no_part_are_left_alone() {
        let mut io = io_with(&[0, 1, 2]);
        io.set_psv(Some(std::sync::Arc::new(Psv { outputs: vec![target(0), target(1), target(2)], ..Psv::default() })));
        assert_eq!(colours(&io), [0, 1, 2]);
        let mut io = io_with(&[0, 1]);
        io.set_psv(None);
        assert_eq!(colours(&io), [0, 1]);
    }

    #[test]
    fn an_export_past_the_declared_targets_renumbers_nothing() {
        let mut io = io_with(&[0, 1, 2]);
        io.set_psv(Some(std::sync::Arc::new(Psv { outputs: vec![target(0), target(3)], ..Psv::default() })));
        assert_eq!(colours(&io), [0, 1, 2]);
    }
}
