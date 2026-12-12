//! `as_dual_source` on modules the emitter's own `Module` builds, checked by
//! `spirv-val` (in the dev shell; a machine without it skips that check).

use super::*;
use victory_spirv_emit::disasm::disassemble_spv;
use victory_spirv_emit::module::{Module, Stage};
use victory_spirv_emit::validate::{Validity, validate_subprocess};

/// A pixel shader storing a constant colour to an output at each of `locations`.
pub(crate) fn pixel(locations: &[u32]) -> Vec<u8> {
    let mut module = Module::new(Stage::Pixel);
    let v4 = module.f32_vecs[2];
    let outs: Vec<_> = locations.iter().map(|&l| module.output_at(l, v4)).collect();
    module.finish("main", |b, function| {
        for (k, out) in outs.iter().enumerate() {
            let c = b.constant_f32(k as f32 * 0.25);
            let f32_ = b.float(32);
            let v4 = b.vector(f32_, 4);
            let value = b.composite_construct(v4, &[c, c, c, c]);
            b.store(out.id, value);
        }
        b.return_void();
        b.end_function(function);
    })
}

fn text(spirv: &[u8]) -> String {
    disassemble_spv(spirv).expect("disassembles")
}

fn valid(spirv: &[u8]) {
    if let Validity::Invalid(why) = validate_subprocess(spirv) {
        panic!("spirv-val refused the module: {why}\n{}", text(spirv));
    }
}

/// `mrt1` becomes `Location 0 Index 1`; the original passes `spirv-val` and so
/// does the variant.
#[test]
fn the_second_output_becomes_index_one_of_location_zero() {
    let plain = pixel(&[0, 1]);
    valid(&plain);
    let dual = as_dual_source(&plain).expect("a module").expect("rewritten");
    valid(&dual);
    let t = text(&dual);
    assert!(t.contains("Index 1"), "{t}");
    assert!(!t.contains("Location 1"), "{t}");
    assert_eq!(t.matches("Location 0").count(), 2, "{t}");
    assert_eq!(t.matches("OpStore").count(), 2, "{t}");
    // Nothing else moved: one decoration more, same length otherwise.
    assert_eq!(dual.len(), plain.len() + 16);
}

/// Outputs at `Location 2` and up become `Private`: their stores stay and write
/// nowhere, and no output past `Location 0` is left for the draw to use.
#[test]
fn outputs_past_the_second_become_private() {
    let plain = pixel(&[0, 1, 2, 5]);
    valid(&plain);
    let dual = as_dual_source(&plain).expect("a module").expect("rewritten");
    valid(&dual);
    let t = text(&dual);
    assert!(!t.contains("Location 2") && !t.contains("Location 5") && !t.contains("Location 1"), "{t}");
    assert_eq!(t.matches("OpVariable").count(), 4, "{t}");
    assert_eq!(t.matches(" Private").count(), 3, "one pointer type and two variables: {t}");
    assert_eq!(t.matches("OpStore").count(), 4, "{t}");
}

/// No second output (or no first) is no variant: the module stays byte for
/// byte what the translation cache holds. A variant is not rewritten twice.
#[test]
fn a_module_without_two_outputs_is_left_alone() {
    for locations in [&[0][..], &[1], &[0, 2], &[]] {
        assert_eq!(as_dual_source(&pixel(locations)), Ok(None), "{locations:?}");
    }
    let dual = as_dual_source(&pixel(&[0, 1])).unwrap().unwrap();
    assert_eq!(as_dual_source(&dual), Ok(None), "already dual-source");
    let vertex = Module::new(Stage::Vertex).finish("main", |b, f| {
        b.return_void();
        b.end_function(f);
    });
    assert_eq!(as_dual_source(&vertex), Ok(None));
    assert!(as_dual_source(&[1, 2, 3]).is_err());
    assert!(as_dual_source(&[0u8; 24]).is_err());
}

/// The same input gives the same bytes: the variant's pipeline-cache entry is stable.
#[test]
fn the_variant_is_deterministic() {
    let plain = pixel(&[0, 1, 3]);
    assert_eq!(as_dual_source(&plain), as_dual_source(&plain));
}

/// `DUAL_SOURCE_SPV=<file.spv>`: a real translated pixel module (e.g. a
/// `PS_Textured_Eight` out of the SPIR-V cache) rewritten and validated.
#[test]
#[ignore = "needs DUAL_SOURCE_SPV"]
fn a_real_module_rewrites_and_validates() {
    let Ok(path) = std::env::var("DUAL_SOURCE_SPV") else { return };
    let plain = std::fs::read(path).expect("module");
    valid(&plain);
    let dual = as_dual_source(&plain).expect("a module").expect("rewritten");
    valid(&dual);
    let t = text(&dual);
    assert!(t.contains("Index 1") && !t.contains("Location 1\n"), "the second output moved");
    println!("{} -> {} bytes, valid", plain.len(), dual.len());
}

/// From SPIR-V 1.4 an entry point lists every global it uses, `Private` ones
/// included: a demoted output stays in the interface there (and leaves it before 1.4).
#[test]
fn a_spirv_1_4_module_keeps_its_demoted_outputs_in_the_interface() {
    let mut plain = pixel(&[0, 1, 2]);
    plain[4..8].copy_from_slice(&0x0001_0400u32.to_le_bytes());
    valid(&plain);
    let dual = as_dual_source(&plain).expect("a module").expect("rewritten");
    valid(&dual);
    let entry = |m: &[u8]| text(m).lines().find(|l| l.contains("OpEntryPoint")).unwrap().matches('%').count();
    assert_eq!(entry(&dual), entry(&plain));
    let old = as_dual_source(&pixel(&[0, 1, 2])).unwrap().unwrap();
    assert_eq!(entry(&old), entry(&pixel(&[0, 1, 2])) - 1);
}

/// `DUAL_SOURCE_ZST=<a.zst,b.zst,...>` (entries of the SPIR-V cache, `<cache>/spirv-<build>/<xx>/<hash>.zst`)
/// and `DUAL_SOURCE_OUT=<dir>`: each translation rewritten, both modules written as
/// `<hash>.spv` / `<hash>-dual.spv` for `spirv-val --target-env vulkan1.3` and interface checks.
#[test]
#[ignore = "needs DUAL_SOURCE_ZST and DUAL_SOURCE_OUT"]
fn real_cache_entries_rewrite() {
    let (Ok(list), Ok(out)) = (std::env::var("DUAL_SOURCE_ZST"), std::env::var("DUAL_SOURCE_OUT")) else { return };
    let out = std::path::PathBuf::from(out);
    std::fs::create_dir_all(&out).unwrap();
    for path in list.split(',').filter(|p| !p.is_empty()) {
        let path = std::path::Path::new(path);
        let hash = path.file_stem().unwrap().to_string_lossy().into_owned();
        let bytes = std::fs::read(path).expect("cache entry");
        let entry: victory_shaders::fast_cache::CachedSpirv =
            victory_shaders::fast_cache::decode_zstd(&bytes).expect("decodes");
        std::fs::write(out.join(format!("{hash}.spv")), &entry.spirv).unwrap();
        match as_dual_source(&entry.spirv) {
            Ok(Some(dual)) => {
                std::fs::write(out.join(format!("{hash}-dual.spv")), &dual).unwrap();
                println!("{hash}: {} -> {} bytes", entry.spirv.len(), dual.len());
            }
            other => println!("{hash}: {other:?}"),
        }
    }
}
