use super::{archive, report, run};

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// The archive run: `ARCHDIFF_FILTER` (default `:`, the effect-named compute
/// shaders), `ARCHDIFF_LIMIT`, `ARCHDIFF_SEED`, `ARCHDIFF_THREADS` (at most 8).
/// Prints the histograms; asserts nothing about them.
#[test]
fn archive_report() {
    let Some(data) = archive::open() else { return };
    let filter = std::env::var("ARCHDIFF_FILTER").unwrap_or_else(|_| ":".into());
    let limit = env_usize("ARCHDIFF_LIMIT", 40);
    let entries = archive::compute(&data, &filter, limit);
    let r = report::run(&entries, env_usize("ARCHDIFF_SEED", 7) as u64, env_usize("ARCHDIFF_THREADS", 4));
    r.print();
    assert!(r.programs == entries.len());
}

/// One program in detail: `ARCHDIFF_FILTER=<name>`, optional `ARCHDIFF_DUMP=<dir>`
/// to leave its `.spv` there. Prints its assembly, root layout and verdicts.
#[test]
fn explain() {
    let (Some(data), Ok(filter)) = (archive::open(), std::env::var("ARCHDIFF_EXPLAIN")) else { return };
    for mut e in archive::compute(&data, &filter, 3) {
        if let Some(n) = std::env::var("ARCHDIFF_PREFIX").ok().and_then(|v| v.parse::<usize>().ok()) {
            let list = victory_shader::gfx10::decode(&e.program.code).unwrap();
            // Instructions after number `n` become `s_endpgm`; branches keep their targets.
            e.program = archive::end_after(&e.program, &list, n - 1);
        }
        println!("== {} {} wave64={} layout={:?}", e.hash, e.name, e.program.wave64, e.program.layout);
        for i in victory_shader::gfx10::decode(&e.program.code).unwrap() {
            if i.name() == Some("s_endpgm") && std::env::var_os("ARCHDIFF_PREFIX").is_some() {
                continue;
            }
            println!("{:5x}  {}", i.offset, i.text(e.program.wave64));
        }
        if let Ok(dir) = std::env::var("ARCHDIFF_DUMP") {
            // Named, so `VICTORY_FRAGMENT_TEST_ONLY` / `VICTORY_FRAGMENT_PROBE` apply to the dump.
            let translated = victory_shader::emit::with_program(&e.hash, || crate::driver::translate_with_registers(&e.program));
            match translated {
                Ok((m, _)) => {
                    std::fs::write(format!("{dir}/{}.spv", e.name.replace([':', '/'], "_")), m).unwrap();
                }
                Err(e) => println!("translate: {e}"),
            }
        }
        for lane in [0usize, 5] {
            println!("lane {lane}: {:?}", run::compare(&e.program, env_usize("ARCHDIFF_SEED", 7) as u64, lane));
        }
    }
}

/// `ARCHDIFF_EXPLAIN=<name>`: the first straight-line prefix that mismatches,
/// with its assembly and the verdict.
#[test]
fn explain_first() {
    let (Some(data), Ok(filter)) = (archive::open(), std::env::var("ARCHDIFF_FIRST")) else { return };
    for e in archive::compute(&data, &filter, 2) {
        let list = victory_shader::gfx10::decode(&e.program.code).unwrap();
        println!("== {}", e.name);
        // `ARCHDIFF_DEEP=1`: cut across branches (`archive::end_after`), every instruction in turn.
        let deep = std::env::var_os("ARCHDIFF_DEEP").is_some();
        if deep && std::env::var_os("ARCHDIFF_LIFT_UDIV").is_none() {
            // The lifted divide leaves its reciprocal temporaries unwritten (proved dead by the
            // lift), which a prefix cut right after it would read as a difference.
            super::super::udiv::test_force::set(Some(false));
        }
        let (seed, lane) = (env_usize("ARCHDIFF_SEED", 7) as u64, env_usize("ARCHDIFF_LANE", 0));
        let mut skips = std::collections::BTreeMap::<String, usize>::new();
        let mut agreed = 0;
        let mut found = false;
        for (k, i) in list.iter().enumerate() {
            let name = i.name().unwrap_or("");
            let cut = if deep {
                archive::end_after(&e.program, &list, k)
            } else {
                if name.starts_with("s_cbranch") || name == "s_branch" || name == "s_endpgm" {
                    println!("no mismatch before the first branch");
                    break;
                }
                let mut cut = e.program.clone();
                cut.code.truncate(i.offset + 4 * i.words.len());
                cut.code.extend_from_slice(&0xBF81_0000u32.to_le_bytes());
                cut
            };
            let live = deep.then(|| archive::read_after(&e.program, i.offset));
            match run::compare_live(&cut, seed, lane, live.as_ref()) {
                // `ARCHDIFF_ALL=1`: list every differing cut, not only the first.
                run::Verdict::Mismatch(m) if std::env::var_os("ARCHDIFF_ALL").is_some() => {
                    println!("#{k} {:#x} {}: {m:?}", i.offset, i.text(e.program.wave64));
                    found = true;
                }
                run::Verdict::Mismatch(m) => {
                    for j in &list[k.saturating_sub(std::env::var("ARCHDIFF_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(12))..=k] {
                        println!("{:5x}  {}", j.offset, j.text(e.program.wave64));
                    }
                    println!("first mismatch after instruction {k}: {m:?}");
                    found = true;
                    break;
                }
                run::Verdict::Match { .. } => agreed += 1,
                run::Verdict::Skip(why) => *skips.entry(why).or_default() += 1,
            }
        }
        println!("prefixes matching {agreed}, skipped {skips:?}, mismatch found {found}");
    }
}

/// Real programs that are known to agree end to end: the registers the
/// translator materialises and every store match on two lanes. Skips when the
/// archive is not on this machine.
#[test]
fn real_programs_agree() {
    let Some(data) = archive::open() else { return };
    for name in [
        "billboard_nobump:CS_ClearAnalytics",
        "ambient_map:CS_AmbientMapClassifyClear",
        "avgLuminanceCompute:SetLuxCompressionInfo",
        "deferred_tiled:CS_ResetShadowMaskScreenBounds",
    ] {
        let found = archive::compute(&data, name, 1);
        let Some(e) = found.first() else { continue };
        for lane in [0usize, 5] {
            match run::compare(&e.program, 7, lane) {
                run::Verdict::Match { stores, .. } => assert!(stores > 0, "{name} stored nothing"),
                other => panic!("{name} lane {lane}: {other:?}"),
            }
        }
    }
}

/// The two views of a descriptor window agree on where the data is, which is
/// the whole premise of comparing a native `s_load` with the stamped read.
#[test]
fn descriptor_views_name_one_base() {
    use super::fake::{MAGIC, Mem, Side};
    let w = vec![(0x1000_0000u64, 0x1000u64, 3u64)];
    let (native, stamped) = (Mem::new(1, Side::Native, w.clone()), Mem::new(1, Side::Stamped, w));
    for g in 0..16u64 {
        let at = 0x1000_0000 + 16 * g;
        let nat = native.read(at, 4) | native.read(at + 4, 4) << 32;
        let base = nat & 0xffff_ffff | (nat >> 32 & 0xffff) << 32;
        // The stamp at `at` has its magic at +0 and its address at +16.
        assert_eq!(stamped.read(at, 4), u64::from(MAGIC));
        let stamp = stamped.read(at + 16, 4) | stamped.read(at + 20, 4) << 32;
        assert_eq!(stamp, base);
        assert_eq!(base, Mem::data_base(3, g + 1));
    }
}

/// The programs that read a lane of the other half (`v_readlane_b32 ..., 63`)
/// translate on a host of 32-lane waves and validate: `ARCHDIFF_WAVE32_NAMES`
/// (comma separated record names, default the programs the wave-32 gate refused:
/// `CS_DefragHeap_ComputeRelocations`, `CS_GenerateShaderBinOffsets`).
/// The one-invocation simulator is a wave64 host, so this is the translator and
/// `spirv-val`, not a run: the run is `tests_lane_rendezvous.rs`'s model.
#[test]
fn wave32_readlane_programs_translate_and_validate() {
    let Some(data) = archive::open() else { return };
    let names = std::env::var("ARCHDIFF_WAVE32_NAMES").unwrap_or_else(|_| {
        "CS_DefragHeap_ComputeRelocations,CS_GenerateShaderBinOffsets".into()
    });
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LANE_XCHG", "rendezvous") };
    victory_shader::emit::set_host_max_wave(32);
    let mut translated = 0;
    for name in names.split(',') {
        for e in archive::compute(&data, name, 8) {
            let t = crate::driver::translate_program(&e.program);
            let t = t.unwrap_or_else(|err| panic!("{}: {err}", e.name));
            if let Some(bad) = super::super::tests::validate(&t.spirv) {
                panic!("{}: not valid SPIR-V: {bad}", e.name);
            }
            translated += 1;
            println!("{} ok, {} bytes", e.name, t.spirv.len());
        }
    }
    victory_shader::emit::set_host_max_wave(0);
    assert!(translated > 0, "no program named in {names}");
}
