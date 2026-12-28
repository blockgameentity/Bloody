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

/// `VICTORY_WATER_REJECT` (default on): the one program it is for, by length and hash. With `0` the code
/// is the title's; on, only the ten loads differ inside it, the rest is appended, and it is valid SPIR-V.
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
            unsafe { std::env::set_var("VICTORY_WATER_REJECT", "0") };
            let mut plain = p.code.clone();
            apply(&mut plain);
            assert_eq!(plain, p.code, "off with 0");
            unsafe { std::env::remove_var("VICTORY_WATER_REJECT") };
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

/// The programs of every record whose name holds `name`, with the container's hash.
fn named(data: &[u8], name: &str) -> Vec<(String, NativeProgram)> {
    let mut out = Vec::new();
    for s in sources(data) {
        let Source::Packed(r) = &s else { continue };
        if !r.name.is_some_and(|n| n.contains(name)) {
            continue;
        }
        let Some(bytes) = s.bytes() else { continue };
        out.extend(programs_of(&bytes).into_iter().map(|p| (hash16(&bytes), p)));
    }
    out
}

/// Byte offsets of the words that differ between `a` and the start of `b`.
fn differing(a: &[u8], b: &[u8]) -> Vec<usize> {
    (0..a.len()).step_by(4).filter(|&at| a[at..at + 4] != b[at..at + 4]).collect()
}

/// `VICTORY_OUTPUT=3440x1440`: the TAA resolve alone, its four widths and nothing else, valid SPIR-V.
#[test]
fn the_taa_width_rule_matches_its_program_in_the_archive() {
    use victory_shader::code_patch::{apply, taa_width};
    let Ok(data) = std::fs::read(RPF) else { return };
    let programs = named(&data, "CS_TAA2_Resolve");
    let ours = |hash: &str| hash == "225f7456a170b50e";
    let patched = |p: &NativeProgram| {
        let mut code = p.code.clone();
        apply(&mut code);
        code
    };
    let mut seen = 0;
    for (hash, p) in &programs {
        let key = (p.code.len(), code_key(&p.code));
        assert_eq!(taa_width::matches(&p.code), ours(hash), "{hash} {key:x?}");
        unsafe { std::env::remove_var("VICTORY_OUTPUT") };
        assert_eq!(patched(p), p.code, "{hash}: a plain run has the title's code");
        unsafe { std::env::set_var("VICTORY_OUTPUT", "2560x1440") };
        assert_eq!(patched(p), p.code, "{hash}: 16:9 has the title's code");
        unsafe { std::env::set_var("VICTORY_OUTPUT", "3440x1440") };
        let code = patched(p);
        if !ours(hash) {
            assert_eq!(code, p.code, "{hash}");
            continue;
        }
        assert_eq!(code.len(), p.code.len());
        // The literals differ in their upper half; the instruction words do not.
        let sites: Vec<usize> = taa_width::SITES.iter().map(|s| s.0 + 4).collect();
        assert_eq!(differing(&p.code, &code), sites);
        // No other 2560.0 is left, and each has its 1440.0.
        let count = |code: &[u8], w: f32| code.as_chunks::<4>().0.iter().filter(|c| **c == w.to_bits().to_le_bytes()).count();
        assert_eq!([count(&code, 2560.0), count(&code, 3440.0), count(&code, 1440.0)], [0, 4, 4]);
        for host in [32, 64] {
            victory_shader::emit::with_host_max_wave(host, || translates(p, hash, host));
        }
        seen += 1;
    }
    assert_eq!(seen, 1);
}

/// `VICTORY_PYRAMID_4X3=1`: its two programs, only the named words, valid SPIR-V; off by default.
#[test]
fn the_pyramid_rule_matches_its_programs_in_the_archive() {
    use victory_shader::code_patch::{apply, pyramid_4x3};
    let Ok(data) = std::fs::read(RPF) else { return };
    let mut seen = 0;
    for (hash, p) in named(&data, "CS_InitDepthPyramid") {
        let ours = ["3935a8f814c8dd55", "3a614259d280901e"].contains(&hash.as_str());
        let key = (p.code.len(), code_key(&p.code));
        let program = pyramid_4x3::program(&p.code);
        assert_eq!(program.is_some(), ours, "{hash} {key:x?}");
        unsafe { std::env::remove_var("VICTORY_PYRAMID_4X3") };
        let mut code = p.code.clone();
        apply(&mut code);
        assert_eq!(code, p.code, "{hash}: off by default");
        unsafe { std::env::set_var("VICTORY_PYRAMID_4X3", "1") };
        apply(&mut code);
        let Some(program) = program else {
            assert_eq!(code, p.code, "{hash}");
            continue;
        };
        assert!(code.len() > p.code.len());
        let mut replaced: Vec<usize> = pyramid_4x3::replaced(program).collect();
        replaced.sort_unstable();
        assert_eq!(differing(&p.code, &code), replaced);
        for host in [32, 64] {
            victory_shader::emit::with_host_max_wave(host, || translates(&p, &hash, host));
        }
        seen += 1;
    }
    assert_eq!(seen, 2);
}

/// The registers the water rule's appended code writes (s[32:39] and v28) hold nothing the title still
/// needs at any of the ten loads: on every way from a load each is written before it is read. A vector
/// write keeps the lanes outside EXEC, so it does not end the search; the old value it carries over is no
/// use by itself. And s[72:73], where it finds the ray IDs, is written once, in the entry block: at every
/// load it is still the table the program itself reads them from.
#[test]
fn the_water_reject_detour_writes_only_dead_registers() {
    use victory_shader::code_patch::water_reject;
    use victory_shader::ir::{self, Reg};
    let Ok(data) = std::fs::read(RPF) else { return };
    let mut seen = 0;
    for s in sources(&data) {
        let Source::Packed(r) = &s else { continue };
        if !r.name.is_some_and(|n| n.contains("CS_TemporalResolve2_Water")) {
            continue;
        }
        let Some(bytes) = s.bytes() else { continue };
        for p in programs_of(&bytes).iter().filter(|p| water_reject::matches(&p.code)) {
            seen += 1;
            let ir = ir::build(&p.code, p.wave64, p.vgprs).expect("ir");
            for reg in [Reg::S(72), Reg::S(73)] {
                let writes = |b: &ir::Block| b.insts.iter().filter(|i| i.writes.iter().any(|w| w.0 == reg)).count();
                assert_eq!(ir.blocks.iter().map(writes).sum::<usize>(), 1, "{reg:?}");
                assert_eq!(writes(&ir.blocks[0]), 1, "{reg:?}");
            }
            for &(at, _) in water_reject::SITES {
                let starts: Vec<(usize, usize)> = (0..ir.blocks.len())
                    .flat_map(|b| {
                        let at_load = move |i: &ir::Inst| i.machine.offset == at;
                        ir.blocks[b].insts.iter().position(at_load).map(|k| (b, k))
                    })
                    .collect();
                assert!(!starts.is_empty(), "no load at {at:#x}");
                for reg in (32..40).map(Reg::S).chain([Reg::V(28)]) {
                    let scalar = matches!(reg, Reg::S(_));
                    let mut todo = starts.clone();
                    let mut entered = vec![false; ir.blocks.len()];
                    while let Some((b, from)) = todo.pop() {
                        let mut written = false;
                        for i in &ir.blocks[b].insts[from..] {
                            let used = i.reads[..i.src_reads].iter().any(|r| r.0 == reg);
                            assert!(!used, "{reg:?} is read at {:#x} after the load at {at:#x}", i.machine.offset);
                            if scalar && i.writes.iter().any(|w| w.0 == reg) {
                                written = true;
                                break;
                            }
                        }
                        if !written {
                            for next in ir.blocks[b].exit.successors() {
                                if !std::mem::replace(&mut entered[next], true) {
                                    todo.push((next, 0));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(seen, 1);
}
