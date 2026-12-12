//! Every `victory_shader::code_patch::CODE` rule matches its program in the
//! title's `shaders.rpf`, word for word, changes nothing outside its stretch,
//! and the patched program translates to valid SPIR-V on the host it is for
//! (skipped without the archive). Only the named records are unpacked.
use victory_shader::code_patch::{CODE, rules};
use victory_shader::native::NativeProgram;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::names::hash16;
use victory_shaders::sources::{Source, sources};
use victory_spirv_emit::validate::{Validity, validate};

const RPF: &str = "/home/desu/gta6/GTA6.Xbox.v1.0.2.1-CYBERLEEK/shaders.rpf";

/// (our hash, a record-name fragment) for each rule of `CODE`, in order.
const PROGRAMS: &[(&str, &str)] = &[
    ("9881dad7309f821a", "CS_CalcChunkOffsets"),
    ("ff50dc44dd404070", "CS_DefragHeap_ComputeRelocations"),
    ("207f9f0000cfb4b0", "CS_DefragHeap_ComputeRelocations"),
];

fn programs_of(bytes: &[u8]) -> Vec<NativeProgram> {
    let Ok(c) = Container::parse(bytes) else { return vec![] };
    let Some(dxil) = c.part(FourCC::DXIL) else { return vec![] };
    native_programs(dxil.data).unwrap_or_default()
}

#[test]
fn every_rule_matches_its_program_in_the_archive() {
    assert_eq!(PROGRAMS.len(), CODE.len());
    let Ok(data) = std::fs::read(RPF) else { return };
    let all = sources(&data);
    for (k, &(hash, name)) in PROGRAMS.iter().enumerate() {
        let rule = &CODE[k];
        let host = if rule.every_host { 64 } else { 32 };
        let mut hits = 0;
        for s in &all {
            let Source::Packed(r) = s else { continue };
            if !r.name.is_some_and(|n| n.contains(name)) {
                continue;
            }
            let Some(bytes) = s.bytes() else { continue };
            if hash16(&bytes) != hash {
                continue;
            }
            for p in programs_of(&bytes) {
                victory_shader::emit::with_host_max_wave(host, || {
                    let matched: Vec<_> = rules(&p.code).collect();
                    assert_eq!(matched.len(), 1, "{hash} {name}: the rule matches its program");
                    assert_eq!((matched[0].fnv, matched[0].from), (rule.fnv, rule.from));
                    let patched = p.patched_code();
                    let changed: Vec<usize> =
                        (0..p.code.len()).step_by(4).filter(|&at| patched[at..at + 4] != p.code[at..at + 4]).collect();
                    assert!(!changed.is_empty(), "{hash}: the rule changes something");
                    assert!(changed.iter().all(|&at| (rule.from..rule.to).contains(&at)), "{hash}: {changed:x?}");
                    let t = victory_spirv_emit::driver::translate_program(&p);
                    let t = t.unwrap_or_else(|e| panic!("{hash} at wave {host}: {e}"));
                    if let Validity::Invalid(e) = validate(&t.spirv) {
                        panic!("{hash} at wave {host}: invalid SPIR-V: {e}");
                    }
                    if !rule.every_host {
                        // A host with the console's waves keeps the title's code.
                        victory_shader::emit::with_host_max_wave(64, || assert_eq!(rules(&p.code).count(), 0));
                        // And the title's code is what this host refuses (nextest runs each
                        // test in a process of its own; the switch is put back at once).
                        unsafe { std::env::set_var("VICTORY_CODE_PATCH", "0") };
                        let plain = victory_spirv_emit::driver::translate_program(&p);
                        unsafe { std::env::remove_var("VICTORY_CODE_PATCH") };
                        let refused = plain.err().map(|e| e.to_string()).unwrap_or_default();
                        assert!(refused.contains("lane 63"), "{hash}: unpatched at wave 32: {refused:?}");
                    }
                });
                hits += 1;
            }
        }
        assert_eq!(hits, 1, "{hash} {name} found once");
    }
}
