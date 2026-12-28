//! What only the native program says: one that asks for fresh memory keeps every load of its module.

use victory_shader::gfx10::{Cache, Fields};
use victory_shader::ir::{self, Program};

use super::super::wants_fresh;
use super::*;

/// The program of `words` and an `s_endpgm`, decoded as a translation does.
fn native(words: &[u32]) -> Program {
    let code: Vec<u8> = words.iter().chain(&[0xBF81_0000]).flat_map(|w| w.to_le_bytes()).collect();
    ir::build(&code, true, 16).expect("it decodes")
}

/// A module that reads one address twice and keeps both words.
fn twice() -> Vec<u8> {
    module(&[read(40, A), read(42, A), keep(0, 40), keep(1, 42)])
}

/// How many loads of [`twice`] the pass removes for `program`, by the rule `post_licm::finish` applies. The whole of
/// `finish` cannot be asked: nothing reads the module's private results, so it drops both loads with or without the pass.
fn removed(program: &Program) -> usize {
    let old = twice();
    if wants_fresh(program) {
        return 0;
    }
    let new = super::super::run(&old).expect("two loads of one address merge");
    assert_eq!(validate(&new), None);
    count(&old, Op::Load) - count(&new, Op::Load)
}

fn cache_of(program: &Program) -> Cache {
    match &program.blocks[0].insts[0].fields {
        Fields::Smem { cache, .. }
        | Fields::Buffer { cache, .. }
        | Fields::Image { cache, .. }
        | Fields::Flat { cache, .. } => *cache,
        other => panic!("no memory access: {other:?}"),
    }
}

/// Each load without cache bits, and the bits (dword 0, dword 1) that are its `glc` and `slc`.
#[allow(clippy::type_complexity)] const LOADS: [(&str, [u32; 2], [u32; 2], Option<[u32; 2]>); 5] = [
    // s12, s[8:11], 0; the encoding has no slc.
    ("s_buffer_load_dword", [0xF420_0304, 0xFA00_0000], [1 << 16, 0], None),
    // v1, v0, s[8:11], 0 offen
    ("buffer_load_dword", [0xE030_1000, 0x8002_0100], [1 << 14, 0], Some([0, 1 << 22])),
    ("tbuffer_load_format_x", [0xE8B0_1000, 0x8002_0100], [1 << 14, 0], Some([0, 1 << 22])),
    // v4, v[1:2]
    ("global_load_dword", [0xDC30_8000, 0x047D_0001], [1 << 16, 0], Some([1 << 17, 0])),
    // v11, v[0:1], s[8:15] dmask:0x1 dim:2D unorm
    ("image_load", [0xF000_1108, 0x0002_0B00], [1 << 13, 0], Some([1 << 25, 0])),
];

#[test]
fn a_plain_program_still_merges() {
    let plain = LOADS.iter().map(|&(name, words, ..)| (name, words.to_vec()));
    // Neither makes a later load read anything newer.
    let others = [("s_dcache_wb", vec![0xF484_0000, 0]), ("s_icache_inv", vec![0xBF93_0000])];
    for (name, words) in plain.chain(others) {
        let p = native(&words);
        assert_eq!(p.blocks[0].insts[0].name(), name);
        assert_eq!(removed(&p), 1, "{name}");
    }
}

#[test]
fn a_load_with_glc_or_slc_keeps_the_module() {
    for (name, words, glc, slc) in LOADS {
        for (bits, is_glc) in [(Some(glc), true), (slc, false)] {
            let Some(bits) = bits else { continue };
            let p = native(&[words[0] | bits[0], words[1] | bits[1]]);
            assert_eq!(p.blocks[0].insts[0].name(), name);
            let cache = cache_of(&p);
            assert_eq!((cache.glc, cache.slc), (is_glc, !is_glc), "{name}");
            assert_eq!(removed(&p), 0, "{name} {cache:?}");
        }
    }
}

#[test]
fn a_cache_invalidation_keeps_the_module() {
    for (name, words) in [
        ("s_dcache_inv", [0xF480_0000, 0]),
        ("s_gl1_inv", [0xF47C_0000, 0]),
        ("buffer_gl0_inv", [0xE1C4_0000, 0]),
        ("buffer_gl1_inv", [0xE1C8_0000, 0]),
    ] {
        // After a plain load, so not only the first instruction is looked at.
        let p = native(&[&LOADS[0].1[..], &words].concat());
        assert_eq!(p.blocks[0].insts[1].name(), name);
        assert_eq!(removed(&p), 0, "{name}");
    }
}

/// `VICTORY_GVN_SMEM`, on by default, merges repeated scalar loads under the same rule.
#[test]
fn a_scalar_load_past_its_cache_is_not_numbered() {
    let (_, words, glc, _) = LOADS[0];
    assert!(super::super::super::gvn::smem_enabled(&native(&words)));
    assert!(!super::super::super::gvn::smem_enabled(&native(&[words[0] | glc[0], words[1]])));
    assert!(!super::super::super::gvn::smem_enabled(&native(&[&words[..], &[0xF480_0000, 0]].concat())));
}
