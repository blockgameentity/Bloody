//! Every `victory_shader::code_patch::CODE` rule matches its program in the
//! title's `shaders.rpf`, word for word, and changes nothing else (skipped
//! without the archive). Only the named records are unpacked.
use victory_shader::code_patch::{CODE, rules};
use victory_shader::native::NativeProgram;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::names::hash16;
use victory_shaders::sources::{Source, sources};

const RPF: &str = "/home/desu/gta6/GTA6.Xbox.v1.0.2.1-CYBERLEEK/shaders.rpf";

/// (our hash, a record-name fragment) for each rule of `CODE`, in order.
const PROGRAMS: &[(&str, &str)] = &[("9881dad7309f821a", "CS_CalcChunkOffsets")];

fn programs_of(bytes: &[u8]) -> Vec<NativeProgram> {
    let Ok(c) = Container::parse(bytes) else { return vec![] };
    let Some(dxil) = c.part(FourCC::DXIL) else { return vec![] };
    native_programs(dxil.data).unwrap_or_default()
}

#[test]
fn every_rule_matches_its_program_in_the_archive() {
    assert_eq!(PROGRAMS.len(), CODE.len());
    let Ok(data) = std::fs::read(RPF) else { return };
    for (k, &(hash, name)) in PROGRAMS.iter().enumerate() {
        let mut hits = 0;
        for s in sources(&data) {
            let Source::Packed(r) = &s else { continue };
            if !r.name.is_some_and(|n| n.contains(name)) {
                continue;
            }
            let Some(bytes) = s.bytes() else { continue };
            for p in programs_of(&bytes) {
                let matched: Vec<_> = rules(&p.code).collect();
                if hash16(&bytes) == hash {
                    assert_eq!(matched.len(), 1, "{hash} {name}: the rule matches its program");
                    assert_eq!((matched[0].fnv, matched[0].from), (CODE[k].fnv, CODE[k].from));
                    let patched = p.patched_code();
                    let changed: Vec<usize> =
                        (0..p.code.len()).step_by(4).filter(|&at| patched[at..at + 4] != p.code[at..at + 4]).collect();
                    assert_eq!(changed, vec![0x1c4, 0x1c8], "{hash}: only the two moves change");
                    hits += 1;
                }
            }
        }
        assert_eq!(hits, 1, "{hash} {name} found once");
    }
}
