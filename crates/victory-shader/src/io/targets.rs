//! Which render target a pixel program's `exp mrt<n>` writes.
//!
//! The console numbers colour exports among the targets a program writes,
//! not by `SV_Target` index: the hardware skips every target whose
//! `SPI_SHADER_COL_FORMAT` is ZERO when it routes `mrt<k>`, and the compiler
//! numbers its exports the same way, by the targets its `CB_SHADER_MASK`
//! (one channel nibble per target) says it writes. A decal writing
//! `SV_Target0` and `SV_Target2` exports `mrt0` and `mrt1`. 221 of the
//! title's pixel programs do this (all `PS_DecorationBlend_*` variants,
//! `examples/mrt_census.rs`).
//!
//! Two rules find the target of `mrt<k>`:
//!
//! - [`by_mask`] (default): the k-th render target whose `CB_SHADER_MASK`
//!   nibble is non-zero, taken only when the exports are exactly
//!   `mrt0..mrtN-1` for the N targets the mask enables and every one of them
//!   is a declared `SV_Target` (a strict subset keeps `mrt<k>` = target k: such
//!   slots fit either numbering). Ported from vodka (GPL-3.0,
//!   `larp-shader/src/emit/lower.rs` `color_outputs`, larp #3259 / #3260).
//! - [`by_psv`] (`VICTORY_MRT_RULE=psv`, the rule before): the k-th
//!   `SV_Target` index the container's `PSV0` part declares. It is wrong
//!   for a program that declares a target it never writes (mask nibble 0):
//!   the hardware skips that target, `by_psv` does not.
//!
//! A program with no mask (0, synthetic programs) or no `PSV0` part falls
//! back to `by_psv`, then to `mrt<k>` = target k.

use super::{Io, Target};

/// `DXIL::SemanticKind` of `SV_Target`.
const TARGET: u8 = 16;

/// The `SV_Target` indices a `PSV0` part declares, sorted, once each.
fn declared(psv: &crate::psv::Psv) -> Vec<u32> {
    let mut d: Vec<u32> = psv.outputs.iter().filter(|e| e.semantic_kind == TARGET).map(|e| e.semantic_index).collect();
    d.sort_unstable();
    d.dedup();
    d
}

/// The colour export slots (`mrt<k>`, bit k) a program writes.
fn slots_of(io: &Io) -> u16 {
    io.exports.iter().fold(0, |m, e| match e.target {
        Target::Color(k @ 0..=7) => m | 1 << k,
        _ => m,
    })
}

/// The target of each `mrt<k>` by `CB_SHADER_MASK` (see the module notes);
/// `None` keeps `mrt<k>` = target k.
pub fn by_mask(cb_shader_mask: u32, declared: &[u32], slots: u16) -> Option<[u8; 8]> {
    let mut map = [0u8; 8];
    let mut count = 0usize;
    for row in 0..8u32 {
        if cb_shader_mask >> (4 * row) & 0xF != 0 {
            if !declared.contains(&row) {
                return None;
            }
            map[count] = row as u8;
            count += 1;
        }
    }
    let renumbers = map[..count].iter().enumerate().any(|(k, &r)| k != usize::from(r));
    (count != 0 && renumbers && u32::from(slots) == (1u32 << count) - 1).then_some(map)
}

/// The target of each `mrt<k>` by the declared `SV_Target` indices (the rule
/// before [`by_mask`]); `None` keeps `mrt<k>` = target k.
pub fn by_psv(declared: &[u32], slots: u16) -> Option<[u8; 8]> {
    let compacted = declared.iter().enumerate().any(|(k, &d)| k as u32 != d);
    let covered = (0..8).filter(|k| slots >> k & 1 != 0).all(|k| k < declared.len() && declared[k] < 8);
    if !(compacted && covered) {
        return None;
    }
    let mut map = [0u8; 8];
    for (k, &d) in declared.iter().take(8).enumerate() {
        map[k] = d.min(7) as u8;
    }
    Some(map)
}

/// `VICTORY_MRT_RULE=psv`: number colour exports by the `PSV0` part alone
/// (the rule before [`by_mask`]). Keyed in the shader caches.
#[inline]
pub fn psv_rule() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => psv_rule_init(&STATE),
    }
}

#[cold]
fn psv_rule_init(state: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var("VICTORY_MRT_RULE").is_ok_and(|v| v == "psv");
    state.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// The target of each `mrt<k>` under the rule in force; `None` keeps
/// `mrt<k>` = target k.
pub fn route(cb_shader_mask: u32, declared: &[u32], slots: u16, psv_only: bool) -> Option<[u8; 8]> {
    if psv_only || cb_shader_mask == 0 {
        return by_psv(declared, slots);
    }
    by_mask(cb_shader_mask, declared, slots)
}

impl Io {
    /// Sets the container's `PSV0` part and renumbers colour exports by
    /// [`by_psv`] (no `CB_SHADER_MASK` known).
    pub fn set_psv(&mut self, psv: Option<std::sync::Arc<crate::psv::Psv>>) {
        self.set_targets(psv, 0);
    }

    /// Sets the container's `PSV0` part and renumbers colour exports to the
    /// render targets [`route`] gives (see the module notes). Nothing is
    /// renumbered without a part.
    pub fn set_targets(&mut self, psv: Option<std::sync::Arc<crate::psv::Psv>>, cb_shader_mask: u32) {
        if let Some(p) = &psv
            && let Some(map) = route(cb_shader_mask, &declared(p), slots_of(self), psv_rule())
        {
            for e in &mut self.exports {
                if let Target::Color(k @ 0..=7) = e.target {
                    e.target = Target::Color(map[usize::from(k)]);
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

    fn mask_of(rows: &[u32]) -> u32 {
        rows.iter().fold(0, |m, r| m | 0x5 << (4 * r))
    }

    fn bits(slots: &[u8]) -> u16 {
        slots.iter().fold(0, |m, &k| m | 1 << k)
    }

    /// Every set of written targets (vodka's `compact_and_direct_exports_for_every_target_mask`):
    /// dense exports go to the k-th enabled target, exports already numbered by target stay.
    #[test]
    fn dense_and_direct_exports_for_every_target_set() {
        for set in 0u16..256 {
            let rows: Vec<u32> = (0..8).filter(|r| set & (1 << r) != 0).collect();
            let dense: Vec<u8> = (0..rows.len() as u8).collect();
            let direct: Vec<u8> = rows.iter().map(|&r| r as u8).collect();
            let mask = mask_of(&rows);
            let dense_is_direct = rows.iter().enumerate().all(|(k, &r)| k as u32 == r);
            match by_mask(mask, &rows, bits(&dense)) {
                Some(map) => {
                    for (k, &r) in rows.iter().enumerate() {
                        assert_eq!(u32::from(map[k]), r, "dense {set:#x}");
                    }
                }
                None => assert!(dense_is_direct, "dense {set:#x} not renumbered"),
            }
            let routed = by_mask(mask, &rows, bits(&direct));
            assert!(routed.is_none() || dense_is_direct, "direct {set:#x}");
        }
    }

    /// A strict subset of the enabled targets keeps `mrt<k>` = target k (vodka's
    /// `ambiguous_exports_keep_direct_rows`), and so does a dual-source program
    /// (two outputs, one enabled target).
    #[test]
    fn ambiguous_exports_keep_direct_targets() {
        let rows = [0, 2, 4];
        assert_eq!(by_mask(0xf0f0f, &rows, bits(&[0, 2])), None);
        assert_eq!(by_mask(0xf000f0f, &rows, bits(&[0, 1, 2])), None);
        assert_eq!(by_mask(0xf, &[0, 1], bits(&[0, 1])), None);
    }

    /// Declared but never written targets are skipped by the mask rule and not
    /// by the PSV rule: the case where the two disagree.
    #[test]
    fn a_declared_target_the_mask_leaves_out_is_skipped() {
        let declared = [0, 1, 2, 3, 4];
        let map = by_mask(0xf0f0f, &declared, bits(&[0, 1, 2])).expect("renumbered");
        assert_eq!(map[..3], [0, 2, 4]);
        assert_eq!(by_psv(&declared, bits(&[0, 1, 2])), None);
        let mut io = io_with(&[2, 0, 1, 2]);
        let psv = Psv { outputs: declared.iter().map(|&d| target(d)).collect(), ..Psv::default() };
        io.set_targets(Some(std::sync::Arc::new(psv.clone())), 0xf0f0f);
        assert_eq!(colours(&io), [4, 0, 2, 4]);
        // Without a mask the PSV rule stands.
        let mut io = io_with(&[0, 1, 2]);
        io.set_targets(Some(std::sync::Arc::new(psv)), 0);
        assert_eq!(colours(&io), [0, 1, 2]);
    }

    /// A target the mask enables that the PSV part does not declare renumbers nothing.
    #[test]
    fn an_enabled_target_not_declared_renumbers_nothing() {
        assert_eq!(by_mask(0xf0f, &[0], bits(&[0, 1])), None);
    }

    /// The two rules agree on the decal case.
    #[test]
    fn both_rules_send_the_decal_mrt1_to_target_2() {
        assert_eq!(by_mask(0xf0f, &[0, 2], bits(&[0, 1])).map(|m| m[1]), Some(2));
        assert_eq!(by_psv(&[0, 2], bits(&[0, 1])).map(|m| m[1]), Some(2));
    }
}
