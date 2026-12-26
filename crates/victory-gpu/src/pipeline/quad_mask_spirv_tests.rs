//! `masked` on modules the emitter's own `Module` builds, checked by
//! `spirv-val` (in the dev shell; a machine without it skips that check), plus a
//! CPU model of the kept-pixel test written from vodka's `draw.rs::masked_out`.

use super::*;
use victory_spirv::enums::BuiltIn;
use victory_spirv_emit::disasm::disassemble_spv;
use victory_spirv_emit::module::{Module, Stage};
use victory_spirv_emit::validate::{Validity, validate_subprocess};

/// A pixel shader storing a constant colour; `frag_coord` makes it read `gl_FragCoord`
/// first, `early` declares `EarlyFragmentTests`.
pub(super) fn pixel(frag_coord: bool, early: bool) -> Vec<u8> {
    let mut module = Module::new(Stage::Pixel);
    let v4 = module.f32_vecs[2];
    let out = module.output_at(0, v4);
    let coord = frag_coord.then(|| module.builtin(BuiltIn::FragCoord, v4));
    if early {
        module.set_early_fragment_tests();
    }
    module.finish("main", |b, function| {
        let f32_ = b.float(32);
        let v4 = b.vector(f32_, 4);
        let mut value = b.constant_f32(0.5);
        value = b.composite_construct(v4, &[value, value, value, value]);
        if let Some(coord) = coord {
            value = b.load(v4, coord.id);
        }
        b.store(out.id, value);
        b.return_void();
        b.end_function(function);
    })
}

pub(super) fn text(spirv: &[u8]) -> String {
    disassemble_spv(spirv).expect("disassembles")
}

pub(super) fn valid(spirv: &[u8]) {
    if let Validity::Invalid(why) = validate_subprocess(spirv) {
        panic!("spirv-val refused the module: {why}\n{}", text(spirv));
    }
}

#[test]
fn a_module_without_frag_coord_gets_one_and_a_kill() {
    let plain = pixel(false, false);
    valid(&plain);
    let m = masked(&plain, 0b0101, false).expect("a module").expect("rewritten");
    valid(&m);
    let t = text(&m);
    assert!(t.contains("BuiltIn FragCoord"), "{t}");
    assert_eq!(t.matches("OpKill").count(), 1, "{t}");
    assert!(t.contains("OpSelectionMerge"), "{t}");
    // The new input is in the entry point's interface (`spirv-val` checks it too).
    let entry = t.lines().find(|l| l.contains("OpEntryPoint")).unwrap();
    assert_eq!(entry.matches('%').count(), 3, "{entry}");
    assert!(t.contains("OpConstant  %4  5"), "the mask is a constant: {t}");
}

#[test]
fn an_existing_frag_coord_is_reused() {
    let plain = pixel(true, false);
    valid(&plain);
    let m = masked(&plain, 0b0011, false).expect("a module").expect("rewritten");
    valid(&m);
    let t = text(&m);
    assert_eq!(t.matches("BuiltIn FragCoord").count(), 1, "{t}");
    assert_eq!(t.matches("OpKill").count(), 1, "{t}");
}

#[test]
fn early_fragment_tests_are_dropped() {
    let plain = pixel(false, true);
    valid(&plain);
    assert!(text(&plain).contains("EarlyFragmentTests"));
    let m = masked(&plain, 0b1010, false).unwrap().unwrap();
    valid(&m);
    assert!(!text(&m).contains("EarlyFragmentTests"), "{}", text(&m));
}

#[test]
fn only_fragment_modules_are_rewritten() {
    let vertex = Module::new(Stage::Vertex).finish("main", |b, f| {
        b.return_void();
        b.end_function(f);
    });
    assert_eq!(masked(&vertex, 1, false), Ok(None));
    assert!(masked(&[1, 2, 3], 1, false).is_err());
    assert!(masked(&[0u8; 24], 1, false).is_err());
}

#[test]
fn the_variant_is_deterministic_and_per_mask() {
    let plain = pixel(false, false);
    assert_eq!(masked(&plain, 0b0110, false), masked(&plain, 0b0110, false));
    assert_ne!(masked(&plain, 0b0110, false), masked(&plain, 0b1001, false));
}

/// The test the spliced code makes, on the CPU: pixel `(x, y)` is kept when bit
/// `(x & 1) | (y & 1) << 1` of the 4-bit set is on (vodka `masked_out`).
fn kept(pixels: u8, x: u32, y: u32) -> bool {
    (u32::from(pixels) >> ((x & 1) | ((y & 1) << 1))) & 1 != 0
}

/// A cross-fade pair of complementary masks draws every pixel of a quad exactly once.
#[test]
fn complementary_masks_cover_each_pixel_once() {
    for a in 0u8..16 {
        let b = !a & 0xf;
        for y in 0..4 {
            for x in 0..4 {
                assert_ne!(kept(a, x, y), kept(b, x, y), "mask {a:#x} at ({x},{y})");
            }
        }
    }
    // Console order: bit 0 = (even, even), 1 = (odd, even), 2 = (even, odd), 3 = (odd, odd).
    assert!(kept(0b0001, 2, 4) && !kept(0b0001, 3, 4) && !kept(0b0001, 2, 5) && !kept(0b0001, 3, 5));
    assert!(kept(0b1000, 3, 5) && !kept(0b1000, 2, 5));
}

/// `QUAD_MASK_ZST_DIR=<cache>/spirv-<build>` and `QUAD_MASK_MAX=<n>`: the first `n`
/// cached translations, every fragment module rewritten (masks 0b0101 and 0b1010, and the run-time one) and validated.
#[test]
#[ignore = "needs QUAD_MASK_ZST_DIR"]
fn real_cache_entries_rewrite_and_validate() {
    let Ok(dir) = std::env::var("QUAD_MASK_ZST_DIR") else { return };
    let max: usize = std::env::var("QUAD_MASK_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(100);
    let (mut fragments, mut other) = (0, 0);
    let files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .flat_map(|d| std::fs::read_dir(d.path()).into_iter().flatten().flatten())
        .take(max)
        .collect();
    for entry in files {
        let bytes = std::fs::read(entry.path()).unwrap();
        let Ok(cached) = victory_shaders::fast_cache::decode_zstd::<victory_shaders::fast_cache::CachedSpirv>(&bytes) else {
            continue;
        };
        for pixels in [0b0101u8, 0b1010, DYNAMIC] {
            match masked(&cached.spirv, pixels, false) {
                Ok(Some(m)) => {
                    valid(&m);
                    fragments += 1;
                }
                Ok(None) => other += 1,
                Err(why) => panic!("{}: {why}", entry.path().display()),
            }
        }
    }
    println!("{fragments} fragment rewrites validated, {other} non-fragment modules left alone");
}

/// Demoting keeps the quad's derivatives: no `OpKill`, the capability and extension declared, and
/// the branch rejoins the program.
#[test]
fn the_demoting_variant_validates_and_never_kills() {
    for frag_coord in [false, true] {
        let m = masked(&pixel(frag_coord, true), 0b0110, true).unwrap().unwrap();
        valid(&m);
        let t = text(&m);
        assert!(t.contains("OpDemoteToHelperInvocation"), "{t}");
        assert!(t.contains("SPV_EXT_demote_to_helper_invocation"), "{t}");
        assert!(!t.contains("OpKill"), "{t}");
    }
}

/// A phi fed by the entry block: after the split its value comes from the block the mask rejoins. Left alone the
/// module is invalid and NVIDIA's compiler crashes on it (2026-12-25, `9e93b8cb9fa4a3a8`).
#[test]
fn a_phi_from_the_entry_block_follows_the_split() {
    let mut module = Module::new(Stage::Pixel);
    let v4 = module.f32_vecs[2];
    let out = module.output_at(0, v4);
    let coord = module.builtin(BuiltIn::FragCoord, v4);
    let plain = module.finish("main", |b, function| {
        let (f32_, bool_) = (b.float(32), b.bool());
        let v4 = b.vector(f32_, 4);
        let at = b.load(v4, coord.id);
        let x = b.composite_extract(f32_, at, 0);
        let (zero, one) = (b.constant_f32(0.0), b.constant_f32(1.0));
        let near = b.ford_less_than(bool_, x, one);
        let start = b.current_label().expect("inside a block");
        let start = b.at(start);
        let [then, done] = [(); 2].map(|()| b.reserve_label().label);
        let (then_block, done_block) = (b.at(then), b.at(done));
        b.selection_merge(done_block, 0);
        b.branch_conditional(near, then_block, done_block);
        b.label(then);
        let sum = b.fadd(f32_, x, one);
        b.branch(done_block);
        b.label(done);
        let v = b.phi(f32_, &[(sum, then_block), (zero, start)]);
        let v = b.composite_construct(v4, &[v, v, v, v]);
        b.store(out.id, v);
        b.return_void();
        b.end_function(function);
    });
    valid(&plain);
    for demote in [false, true] {
        valid(&masked(&plain, 0b1000, demote).unwrap().unwrap());
    }
}
