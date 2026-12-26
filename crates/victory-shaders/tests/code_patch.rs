//! Every `victory_shader::code_patch` rule matches its program in the title's
//! `shaders.rpf`, word for word, changes nothing outside its stretches, and the
//! patched program translates to valid SPIR-V on the host it is for (skipped
//! without the archive). Only the named records are unpacked.
use victory_shader::code_patch::{Code, all, code_key, rules};
use victory_shader::native::NativeProgram;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::names::hash16;
use victory_shaders::sources::{Source, sources};
use victory_spirv_emit::validate::{Validity, validate};

const RPF: &str = "/home/desu/gta6/GTA6.Xbox.v1.0.2.1-CYBERLEEK/shaders.rpf";

/// (our hash, a record-name fragment, the host wave its rules are for) of every
/// program with a rule.
const PROGRAMS: &[(&str, &str, u32)] = &[
    ("9881dad7309f821a", "CS_CalcChunkOffsets", 64),
    ("ff50dc44dd404070", "CS_DefragHeap_ComputeRelocations", 32),
    ("207f9f0000cfb4b0", "CS_DefragHeap_ComputeRelocations", 32),
    ("9c1b9eba2ed60a8d", "CS_TransmissionVolumetrics_Tiled", 64),
    ("75e5d4a9ba704312", "CS_TransmissionVolumetrics_Tiled_LocalLights", 32),
    ("eafaa1e48defad03", "CS_TransmissionVolumetrics", 64),
    ("78a1547e5327a659", "CS_TransmissionVolumetrics_VolumePortalsOnly", 64),
    ("1104342644cb7aa0", "CS_TransmissionVolumetrics_GenerateTiles", 32),
    ("cc64cd0b29f11c50", "PS_PedTexturedCutOutTint_Zero", 64),
    ("0a8b418e72417075", "PS_PedTexturedCutOutTint_Zero", 64),
    ("1c49953fe8baf154", "PS_PedTexturedCutOutTint_Zero", 64),
    ("5d532a547213fa29", "PS_PedTexturedCutOutTint_Zero", 64),
    ("85414eaacc4b1d70", "PS_PedTexturedCutOutTint_Zero", 64),
    ("de10152e73390351", "PS_PedTexturedCutOutTint_Zero", 64),
    ("4ad64e654bd3a441", "PS_PedTexturedCutOutTint_Zero", 64),
    ("39d6f81c5f2912b5", "PS_PedTexturedCutOutTint_Zero", 64),
    ("3d74a2d0e73f745e", "PS_PedTexturedCutOutTint_Zero", 64),
    ("360223a4d4227e3c", "PS_PedTexturedCutOutTint_Zero", 64),
    ("6e91a64c16117fbe", "CS_GenerateRayCoords", 64),
];

fn programs_of(bytes: &[u8]) -> Vec<NativeProgram> {
    let Ok(c) = Container::parse(bytes) else { return vec![] };
    let Some(dxil) = c.part(FourCC::DXIL) else { return vec![] };
    native_programs(dxil.data).unwrap_or_default()
}

fn words(code: &[u8], from: usize, to: usize) -> Vec<String> {
    (from..to.min(code.len()))
        .step_by(4)
        .map(|a| format!("{:#010x}", u32::from_le_bytes(code[a..a + 4].try_into().expect("4 bytes"))))
        .collect()
}

fn translates(p: &NativeProgram, hash: &str, host: u32) {
    let t = victory_spirv_emit::driver::translate_program(p).unwrap_or_else(|e| panic!("{hash} at wave {host}: {e}"));
    if let Validity::Invalid(e) = validate(&t.spirv) {
        panic!("{hash} at wave {host}: invalid SPIR-V: {e}");
    }
}

#[test]
fn every_rule_matches_its_program_in_the_archive() {
    let Ok(data) = std::fs::read(RPF) else { return };
    // Opt-in rules too (nextest runs each test in a process of its own).
    unsafe { std::env::set_var("VICTORY_CODE_PATCH", "all") };
    let all_sources = sources(&data);
    let mut seen = 0;
    for &(hash, name, host) in PROGRAMS {
        let mut hits = 0;
        for s in &all_sources {
            let Source::Packed(r) = s else { continue };
            if !r.name.is_some_and(|n| n.contains(name)) {
                continue;
            }
            let Some(bytes) = s.bytes() else { continue };
            if hash16(&bytes) != hash {
                continue;
            }
            for p in programs_of(&bytes) {
                let key = (p.code.len(), code_key(&p.code));
                let mine: Vec<&Code> = all().filter(|r| (r.len, r.fnv) == key).collect();
                if mine.is_empty() {
                    continue;
                }
                victory_shader::emit::with_host_max_wave(host, || {
                    let matched: Vec<&Code> = rules(&p.code).collect();
                    for r in &mine {
                        let hit = matched.iter().any(|m| m.from == r.from);
                        assert_eq!(
                            hit,
                            r.every_host || host == 32,
                            "{hash} {name} rule at {:#x}: title words {:?}, rule expects {:x?}",
                            r.from,
                            words(&p.code, r.from, r.to),
                            r.was
                        );
                    }
                    // The code rules alone (a pixel program has export patches of its own).
                    let mut patched = p.code.clone();
                    victory_shader::code_patch::apply(&mut patched);
                    let changed: Vec<usize> =
                        (0..p.code.len()).step_by(4).filter(|&at| patched[at..at + 4] != p.code[at..at + 4]).collect();
                    assert!(!changed.is_empty(), "{hash}: the rules change something");
                    let inside = |at: &usize| matched.iter().any(|r| (r.from..r.to).contains(at));
                    assert!(changed.iter().all(inside), "{hash}: {changed:x?}");
                    translates(&p, hash, host);
                    seen += matched.len();
                });
                if mine.iter().any(|r| !r.every_host) {
                    // A host with the console's waves keeps the title's code there.
                    victory_shader::emit::with_host_max_wave(64, || {
                        assert!(rules(&p.code).all(|r| r.every_host), "{hash}: a 32-lane rule at wave 64");
                    });
                }
                hits += 1;
            }
        }
        assert_eq!(hits, 1, "{hash} {name} found once");
    }
    assert_eq!(seen, all().count(), "every rule was checked on its program");
}

/// The DefragHeap programs are what a 32-lane host refuses without their rule.
#[test]
fn the_defrag_scan_is_refused_at_wave_32_without_its_rule() {
    let Ok(data) = std::fs::read(RPF) else { return };
    unsafe { std::env::set_var("VICTORY_CODE_PATCH", "0") };
    let mut refused = 0;
    for s in sources(&data) {
        let Source::Packed(r) = &s else { continue };
        if !r.name.is_some_and(|n| n.contains("CS_DefragHeap_ComputeRelocations")) {
            continue;
        }
        let Some(bytes) = s.bytes() else { continue };
        if !["ff50dc44dd404070", "207f9f0000cfb4b0"].contains(&hash16(&bytes).as_str()) {
            continue;
        }
        for p in programs_of(&bytes) {
            victory_shader::emit::with_host_max_wave(32, || {
                let e = victory_spirv_emit::driver::translate_program(&p).err().map(|e| e.to_string()).unwrap_or_default();
                assert!(e.contains("lane 63"), "unpatched at wave 32: {e:?}");
            });
            refused += 1;
        }
    }
    assert_eq!(refused, 2);
}

/// `VICTORY_WATER_REJECT=1`: the one program it is for, by length and hash. Off, the code is the
/// title's; on, only the ten loads differ inside it, the rest is appended, and it is valid SPIR-V.
#[test]
fn the_water_reject_rule_matches_its_program_in_the_archive() {
    use victory_shader::code_patch::{apply, water_reject};
    let Ok(data) = std::fs::read(RPF) else { return };
    let mut seen = 0;
    for s in sources(&data) {
        let Source::Packed(r) = &s else { continue };
        if !r.name.is_some_and(|n| n.contains("CS_TemporalResolve2")) {
            continue;
        }
        let Some(bytes) = s.bytes() else { continue };
        let ours = hash16(&bytes) == "220dec4770fa2d94";
        for p in programs_of(&bytes) {
            assert_eq!(water_reject::matches(&p.code), ours, "{}", hash16(&bytes));
            unsafe { std::env::remove_var("VICTORY_WATER_REJECT") };
            let mut plain = p.code.clone();
            apply(&mut plain);
            assert_eq!(plain, p.code, "off by default");
            unsafe { std::env::set_var("VICTORY_WATER_REJECT", "1") };
            let mut patched = p.code.clone();
            apply(&mut patched);
            if !ours {
                assert_eq!(patched, p.code);
                continue;
            }
            assert!(patched.len() > p.code.len());
            let inside = |a: usize| water_reject::SITES.iter().any(|&(at, was)| (at..at + 4 * was.len()).contains(&a));
            for a in (0..p.code.len()).step_by(4) {
                assert_eq!(patched[a..a + 4] != p.code[a..a + 4], inside(a), "{a:#x}");
            }
            for host in [32, 64] {
                victory_shader::emit::with_host_max_wave(host, || translates(&p, "220dec4770fa2d94", host));
            }
            seen += 1;
        }
    }
    assert_eq!(seen, 1);
}
