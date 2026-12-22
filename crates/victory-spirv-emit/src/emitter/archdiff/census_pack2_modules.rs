//! Every container of `shaders.rpf` translated with `VICTORY_PACK2_CHANNELS` off and on.
//!
//! `pack2_modules`: a program without a `pack2` output must be the same bytes (and the same
//! refusal), every changed module must pass `spirv-val`, and in every linked pair (the books of
//! `PACK2_BOOKS` and the 16 known broken ones) each `Location` the pixel module loads must be
//! declared and stored by the vertex or mesh module. `PACK2_JOBS` threads (8).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;
use victory_game::sgd5;
use victory_shader::native::{StageIo, native_programs};
use victory_shader::{Container, FourCC};
use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

use super::archive::{hash16, open};
use super::census_pack2::{outputs, pairs};

/// The linked pairs `row + 1` broke (`docs/status/pack2-row2-2026-12-22.md`).
const BROKEN: [(&str, &str); 16] = [
    ("00869e807418e428", "3181ce637bd9ecb9"),
    ("ed5a8f14dcdd9aa2", "a3ad16b06c255a75"),
    ("53e90ca468336fc7", "d60e051fae3405ae"),
    ("e87cbf33d5c1aeec", "8d18f488f6523ba8"),
    ("7203c143c1353583", "6cbf298708e54c90"),
    ("7203c143c1353583", "dda4715d92545149"),
    ("7ca143946185ad6d", "c9fa62dcf5c72437"),
    ("7dee46cc3a3152db", "51077436a3e12bfd"),
    ("7dee46cc3a3152db", "db54d3206f439ca7"),
    ("8116711d4a226c79", "8661861370fd246b"),
    ("8116711d4a226c79", "8ad9566cf6f7f719"),
    ("964d68dd9689f6ce", "66cf4359202830b1"),
    ("964d68dd9689f6ce", "c3902450dd4e94de"),
    ("b683cf7c6a7e4163", "d64346b473d2710d"),
    ("8b7da998364145f3", "a54b626c63e35c35"),
    ("b20ea957c4f41ae0", "153bf97d7fc5d12e"),
];

struct Unit {
    hash: String,
    bytes: Vec<u8>,
    pack2: bool,
}

/// The digest of a module, or the refusal.
type Outcome = Result<u64, String>;

/// `Location`s of the `class` variables that `access` (load or store) reaches.
fn locations(module: &[u8], class: StorageClass, access: Op) -> BTreeSet<u32> {
    let parsed = victory_spirv::parse::parse(module).expect("parses");
    let vars: BTreeSet<u32> = parsed
        .iter()
        .filter(|i| i.op == Op::Variable as u32 && i.operands.get(2) == Some(&(class as u32)))
        .map(|i| i.operands[1])
        .collect();
    let mut base: HashMap<u32, u32> = vars.iter().map(|&v| (v, v)).collect();
    for i in parsed.iter().filter(|i| i.op == Op::AccessChain as u32) {
        if vars.contains(&i.operands[2]) {
            base.insert(i.operands[1], i.operands[2]);
        }
    }
    let pointer = usize::from(access as u32 == Op::Load as u32) * 2;
    let used: BTreeSet<u32> = parsed
        .iter()
        .filter(|i| i.op == access as u32)
        .filter_map(|i| base.get(&i.operands[pointer]).copied())
        .collect();
    parsed
        .iter()
        .filter(|i| i.op == Op::Decorate as u32 && i.operands.get(1) == Some(&30) && used.contains(&i.operands[0]))
        .map(|i| i.operands[2])
        .collect()
}

/// One pass over `units`: each outcome, and the modules of `keep`. With `against`, every module
/// that differs from it is validated.
fn pass(units: &[Unit], keep: &BTreeSet<&str>, against: Option<&[Outcome]>) -> (Vec<Outcome>, HashMap<String, Vec<u8>>, Vec<String>) {
    let jobs = std::env::var("PACK2_JOBS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<(usize, Outcome)>> = Mutex::new(Vec::new());
    let kept = Mutex::new(HashMap::new());
    let invalid = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..jobs {
            std::thread::Builder::new()
                .stack_size(256 << 20)
                .spawn_scoped(scope, || loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let Some(unit) = units.get(at) else { break };
                    if at % 1000 == 0 {
                        println!("progress {at} of {}", units.len());
                    }
                    let translated = std::panic::catch_unwind(|| {
                        victory_shader::emit::with_program(&unit.hash, || crate::driver::translate(&unit.bytes))
                    });
                    let outcome = match translated {
                        Ok(Ok(t)) => {
                            let digest = {
                                let mut h = std::hash::DefaultHasher::new();
                                std::hash::Hash::hash(&t.spirv, &mut h);
                                std::hash::Hasher::finish(&h)
                            };
                            if against.is_some_and(|a| a[at] != Ok(digest))
                                && let Some(err) = crate::emitter::tests::validate(&t.spirv)
                            {
                                invalid.lock().push(format!("{}: {err}", unit.hash));
                            }
                            if keep.contains(unit.hash.as_str()) {
                                kept.lock().insert(unit.hash.clone(), t.spirv);
                            }
                            Ok(digest)
                        }
                        Ok(Err(e)) => Err(e.to_string()),
                        Err(_) => Err("panic".to_owned()),
                    };
                    results.lock().push((at, outcome));
                })
                .expect("spawn");
        }
    });
    let mut results = results.into_inner();
    results.sort_by_key(|r| r.0);
    (results.into_iter().map(|r| r.1).collect(), kept.into_inner(), invalid.into_inner())
}

#[test]
#[ignore = "translates the title's whole shaders.rpf twice"]
fn pack2_modules() {
    let data = open().expect("shaders.rpf");
    let filter = std::env::var("PACK2_ONLY").unwrap_or_default();
    let mut seen = BTreeSet::new();
    let mut units = Vec::new();
    for record in sgd5::records(&data) {
        let Some(bytes) = record.unpack() else { continue };
        let hash = hash16(&bytes);
        if !hash.starts_with(&filter) || !seen.insert(hash.clone()) {
            continue;
        }
        let Ok(container) = Container::parse(&bytes) else { continue };
        let Some(dxil) = container.part(FourCC::DXIL) else { continue };
        let Ok(programs) = native_programs(dxil.data) else { continue };
        if programs.is_empty() {
            continue;
        }
        // Outputs, or a pixel program's inputs: `VICTORY_PACK2_CHANNELS` changes both.
        let pack2 = programs.iter().any(|p| {
            outputs(p).iter().any(|o| o.pack2) || matches!(&p.io, StageIo::Ps { inputs, .. } if inputs.iter().any(|i| i.pack2))
        });
        units.push(Unit { hash, bytes, pack2 });
    }
    let mut linked = pairs();
    linked.extend(BROKEN.iter().map(|&(v, p)| (v.to_owned(), p.to_owned())));
    let keep: BTreeSet<&str> = linked.iter().flat_map(|(v, p)| [v.as_str(), p.as_str()]).collect();
    println!("containers {}, with pack2 outputs or inputs {}, linked pairs {}", units.len(), units.iter().filter(|u| u.pack2).count(), linked.len());
    // What a run on NVIDIA sets.
    victory_shader::emit::set_host_max_wave(32);

    // SAFETY: no translator thread is running between the passes.
    unsafe { std::env::set_var("VICTORY_PACK2_CHANNELS", "0") };
    let (off, off_modules, _) = pass(&units, &keep, None);
    // SAFETY: as above.
    unsafe { std::env::remove_var("VICTORY_PACK2_CHANNELS") };
    let (on, on_modules, invalid) = pass(&units, &keep, Some(&off));

    let mut count = BTreeMap::new();
    let mut wrong = Vec::new();
    for ((unit, off), on) in units.iter().zip(&off).zip(&on) {
        let kind = match (off, on) {
            (Ok(a), Ok(b)) if a == b => "same module",
            (Ok(_), Ok(_)) => "changed module",
            (Err(a), Err(b)) if a == b => "same refusal",
            (Err(_), Err(_)) => "changed refusal",
            (Ok(_), Err(_)) => "new refusal",
            (Err(_), Ok(_)) => "refusal gone",
        };
        *count.entry((unit.pack2, kind)).or_insert(0usize) += 1;
        if !matches!(kind, "same module" | "same refusal") && (!unit.pack2 || kind != "changed module") {
            wrong.push(format!("{} {kind} {off:?} {on:?}", unit.hash));
        }
    }
    println!("(has pack2, off -> on) {count:#?}");
    println!("invalid changed modules {}: {:#?}", invalid.len(), &invalid[..invalid.len().min(10)]);
    println!("unexpected {}: {:#?}", wrong.len(), &wrong[..wrong.len().min(10)]);

    for (label, modules) in [("off", &off_modules), ("on", &on_modules)] {
        let (mut checked, mut bad, mut bad_known) = (0usize, Vec::new(), 0usize);
        for (v, p) in &linked {
            let (Some(vm), Some(pm)) = (modules.get(v), modules.get(p)) else { continue };
            checked += 1;
            let written = locations(vm, StorageClass::Output, Op::Store);
            let missing: Vec<u32> = locations(pm, StorageClass::Input, Op::Load).difference(&written).copied().collect();
            if !missing.is_empty() {
                bad_known += usize::from(BROKEN.contains(&(v.as_str(), p.as_str())));
                bad.push(format!("{v} + {p} missing {missing:?}"));
            }
        }
        println!("{label}: {checked} pairs checked, {} read a Location nobody writes ({bad_known} of the 16)", bad.len());
        for line in &bad {
            println!("  {label} {line}");
        }
        let known = BROKEN.iter().filter(|(v, p)| modules.contains_key(*v) && modules.contains_key(*p)).count();
        println!("{label}: {known} of the 16 pairs translated");
    }
    assert!(invalid.is_empty() && wrong.is_empty());
}
