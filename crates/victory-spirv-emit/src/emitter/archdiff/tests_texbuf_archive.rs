//! `VICTORY_UAV_TEX_BUFFER` against the title's real programs (`tests_texbuf` has the synthetic ones).
//!
//! * `texbuf_family_modes`: the exposure family and the ped skinning kernels, translated under `=0`, the default
//!   (`exposure`) and `=1`: the default changes exactly the pixel programs that *store* typed buffers and leaves
//!   every compute program byte-identical to `=0` (skinning cannot meet a tagged descriptor, there is no branch).
//! * `texbuf_census`: every program of the archive with a typed `buffer_{store,load}_format_*`, by stage, and
//!   which of them the default branches.
//!
//! `scripts/shell cargo nextest run -p victory-spirv-emit texbuf_family_modes texbuf_census --run-ignored all --no-capture`.

use victory_game::sgd5;
use victory_shader::native::{HwStage, native_programs};
use victory_shader::{Container, FourCC};
use victory_spirv::ops::Op;

use super::archive;
use crate::emitter::tests::count;
use crate::emitter::tests_texbuf::with_mode;
use crate::emitter::texbuf::Mode;

/// Exposure family (pixel) and ped skinning kernels (compute), by content hash.
const FAMILY: &[(&str, &str, bool)] = &[
    // (hash, name, the default changes it)
    ("11fb74ca366b6960", "PS_ResetExposure", true),
    ("60024d156277265a", "PS_CalculateExposure", true),
    ("a3b2751267226505", "PS_SetExposurePrevious", true),
    ("bb47f54a3e74477e", "PS_CompositeNMB", false),
    ("2b01576397e1cc14", "PS_CompositeNMBNoise", false),
    // Pixel programs with typed stores that are not exposure: the ped clothing alpha prepass and a shadow program.
    ("1696bd7b731361e6", "PS_PedAlphaPrepass_70522ddb", false),
    ("4d047e2aea710b97", "PS_AlphaPrepass_eb34a03f", false),
    ("d71bb63f04dcb025", "PS_ShadowRender_CSM_ST_SOFT8", false),
    ("8df13f178f238e11", "CS_PedStandardSkinning_9", false),
    ("043bea6cf0fba4c9", "CS_PedStandardSkinning_11", false),
    ("1d0180fc0ce5d640", "CS_PosOnlyLodSkinning", false),
];

fn translate(program: &victory_shader::native::NativeProgram, hash: &str, mode: Mode) -> Vec<u8> {
    with_mode(mode, || {
        victory_shader::emit::with_host_max_wave(32, || victory_shader::emit::with_program(hash, || crate::driver::translate_program(program)))
            .expect("translates")
            .spirv
    })
}

#[test]
#[ignore = "reads shaders.rpf"]
fn texbuf_family_modes() {
    let Some(data) = archive::open() else { return };
    let hashes: Vec<&str> = FAMILY.iter().map(|f| f.0).collect();
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_HASH", hashes.join(",")) };
    let mut seen = 0;
    for stage in ["ps", "cs"] {
        // SAFETY: as above.
        unsafe { std::env::set_var("ARCHDIFF_STAGE", stage) };
        for e in archive::compute(&data, "", 64) {
            let Some(&(_, name, changes)) = FAMILY.iter().find(|f| e.hash.starts_with(f.0)) else { continue };
            seen += 1;
            let (off, def, all) = (translate(&e.program, &e.hash, Mode::Off), translate(&e.program, &e.hash, Mode::Exposure), translate(&e.program, &e.hash, Mode::All));
            let writes = |m: &[u8]| count(m, Op::ImageWrite);
            let reads = |m: &[u8]| count(m, Op::ImageRead);
            println!(
                "{} {name} [{stage}]: =0 {} B | default {} B ({}% , {} image writes, {} reads) | =1 {} B ({}%, {} writes, {} reads)",
                e.hash,
                off.len(),
                def.len(),
                100 * def.len() / off.len(),
                writes(&def),
                reads(&def),
                all.len(),
                100 * all.len() / off.len(),
                writes(&all),
                reads(&all),
            );
            assert_eq!(reads(&def), 0, "{name}: the default branches no load");
            if changes {
                assert!(writes(&def) > 0 && off != def, "{name}: the default branches the exposure store");
            } else {
                assert_eq!(off, def, "{name}: byte-identical under the default");
            }
        }
    }
    assert_eq!(seen, FAMILY.len(), "every family member found");
}

#[test]
#[ignore = "reads shaders.rpf"]
fn texbuf_census() {
    let Some(data) = archive::open() else { return };
    // (stage, programs, with a typed store, with a typed load)
    let mut by_stage: std::collections::BTreeMap<String, [usize; 3]> = Default::default();
    let mut pixel_stores = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for record in sgd5::records(&data) {
        let Some(bytes) = record.unpack() else { continue };
        let hash = archive::hash16(&bytes);
        if !seen.insert(hash.clone()) {
            continue;
        }
        let Ok(container) = Container::parse(&bytes) else { continue };
        let Some(dxil) = container.part(FourCC::DXIL) else { continue };
        let Ok(programs) = native_programs(dxil.data) else { continue };
        for program in programs {
            let Ok(list) = victory_shader::gfx10::decode(&program.patched_code()) else { continue };
            let has = |prefix: &str| list.iter().any(|i| i.name().is_some_and(|n| n.starts_with(prefix)));
            let (store, load) = (has("buffer_store_format"), has("buffer_load_format"));
            let row = by_stage.entry(format!("{:?}", program.stage)).or_default();
            row[0] += 1;
            row[1] += usize::from(store);
            row[2] += usize::from(load);
            if store && program.stage == HwStage::Ps {
                pixel_stores.push(format!("{hash} {}", record.name.unwrap_or("?")));
            }
        }
    }
    for (stage, [programs, stores, loads]) in &by_stage {
        println!("{stage}: {programs} programs, {stores} with buffer_store_format, {loads} with buffer_load_format");
    }
    println!("the default branches {} pixel programs:", pixel_stores.len());
    for line in &pixel_stores {
        println!("  {line}");
    }
    assert!(!pixel_stores.is_empty());
}
