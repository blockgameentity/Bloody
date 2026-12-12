//! A census table of translated programs under translator switches: SPIR-V instructions, memory
//! loads, texture ops, branches, selects, LDS accesses, barriers and subgroup ops, at host waves
//! 32 and 64, for the plain translation (`VICTORY_LANE_NATIVE=0`), the default and the default
//! plus `VICTORY_EXACT_REGIONS=1`. It is the benchmark against the programs vodka replaces by hand
//! (skuza-oss/vodka, GPL-3.0, fork of larp, `shaders/replace/`; the hash map is
//! `docs/vodka-map.md`).
//!
//! `ARCHDIFF_TABLE=<file>`: every 16-digit hex word of the file is one of our hashes;
//! `cargo nextest run -p victory-spirv-emit census_table --no-capture`. One tab-separated row per
//! program, host and side. No archive or no `ARCHDIFF_TABLE`: nothing runs.

use std::collections::{HashMap, HashSet};

use victory_game::sgd5;
use victory_spirv::parse::parse;

use super::archive;

const WORKGROUP: u32 = 4;
const UNIFORM: u32 = 2;
const STORAGE_BUFFER: u32 = 12;
const PHYSICAL: u32 = 5349;

/// `[insts, memory loads, memory stores, texture ops, branches, selects, LDS ops, barriers,
/// subgroup ops]` of a module.
pub(super) fn census(spirv: &[u8]) -> [usize; 9] {
    let Some(insts) = parse(spirv) else { return [0; 9] };
    // Pointer type -> storage class; result id -> its type.
    let mut class: HashMap<u32, u32> = HashMap::new();
    let mut ty: HashMap<u32, u32> = HashMap::new();
    for i in &insts {
        match i.op {
            32 => {
                class.insert(i.operands[0], i.operands[1]);
            }
            // OpTypeUntypedPointerKHR.
            4417 => {
                class.insert(i.operands[0], i.operands[1]);
            }
            // OpVariable / OpUntypedVariableKHR: type, id, storage class.
            59 | 4418 => {
                ty.insert(i.operands[1], i.operands[0]);
            }
            _ if i.operands.len() >= 2 && has_result_type(i.op) => {
                ty.insert(i.operands[1], i.operands[0]);
            }
            _ => {}
        }
    }
    let class_of = |ptr: u32| ty.get(&ptr).and_then(|t| class.get(t)).copied();
    let memory = |c: Option<u32>| matches!(c, Some(UNIFORM | STORAGE_BUFFER | PHYSICAL));
    let mut out = [0usize; 9];
    out[0] = insts.len();
    for i in &insts {
        match i.op {
            // OpLoad: type, id, pointer.
            61 => {
                let c = class_of(i.operands[2]);
                out[1] += usize::from(memory(c));
                out[6] += usize::from(c == Some(WORKGROUP));
            }
            // OpStore: pointer, object.
            62 => {
                let c = class_of(i.operands[0]);
                out[2] += usize::from(memory(c));
                out[6] += usize::from(c == Some(WORKGROUP));
            }
            // Atomics: AtomicStore (228) has the pointer first; the others type, id, pointer.
            228 => out[6] += usize::from(class_of(i.operands[0]) == Some(WORKGROUP)),
            227 | 229..=242 => out[6] += usize::from(class_of(i.operands[2]) == Some(WORKGROUP)),
            87..=99 => out[3] += 1,
            250 | 251 => out[4] += 1,
            169 => out[5] += 1,
            224 => out[7] += 1,
            333..=366 => out[8] += 1,
            _ => {}
        }
    }
    out
}

/// Whether `op` starts with a result type and a result id (the ops this census follows).
fn has_result_type(op: u32) -> bool {
    matches!(op, 55 | 61 | 65 | 66 | 67 | 70 | 120 | 124 | 169 | 245 | 4419 | 4420 | 4421 | 4423 | 5341)
}

/// Sets the side's switches and the host wave for `f`.
fn side<T>(name: &str, host: u32, f: impl FnOnce() -> T) -> T {
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe {
        std::env::remove_var("VICTORY_LANE_NATIVE");
        std::env::remove_var("VICTORY_EXACT_REGIONS");
        match name {
            "base" => std::env::set_var("VICTORY_LANE_NATIVE", "0"),
            "regions" => std::env::set_var("VICTORY_EXACT_REGIONS", "1"),
            _ => {}
        }
    }
    let prev = victory_shader::emit::host_max_wave();
    victory_shader::emit::set_host_max_wave(host);
    let out = f();
    victory_shader::emit::set_host_max_wave(prev);
    out
}

#[test]
fn census_table() {
    let (Some(data), Ok(file)) = (archive::open(), std::env::var("ARCHDIFF_TABLE")) else { return };
    let text = std::fs::read_to_string(&file).expect("ARCHDIFF_TABLE reads");
    let wanted: HashSet<&str> = text
        .split(|c: char| !c.is_ascii_hexdigit())
        .filter(|w| w.len() == 16)
        .collect();
    println!("hash\tname\thost\tside\tinsts\tloads\tstores\ttex\tbranches\tselects\tlds\tbarriers\tsubgroup\tvalid");
    let mut seen = HashSet::new();
    for record in sgd5::records(&data) {
        let Some(bytes) = record.unpack() else { continue };
        let hash = archive::hash16(&bytes);
        if !wanted.contains(hash.as_str()) || !seen.insert(hash.clone()) {
            continue;
        }
        let name = record.name.unwrap_or("");
        for host in [32u32, 64] {
            for s in ["base", "default", "regions"] {
                match side(s, host, || crate::driver::translate(&bytes)) {
                    Ok(t) => {
                        let c = census(&t.spirv);
                        let ok = crate::validate::validate(&t.spirv).reason().is_none();
                        let cols = c.iter().map(usize::to_string).collect::<Vec<_>>().join("\t");
                        println!("{hash}\t{name}\t{host}\t{s}\t{cols}\t{ok}");
                    }
                    Err(e) => println!("{hash}\t{name}\t{host}\t{s}\trefused {}", e.to_string().chars().take(80).collect::<String>()),
                }
            }
        }
    }
    println!("programs found: {} of {}", seen.len(), wanted.len());
}

/// `ARCHDIFF_EXACT=1`: every compute program of the archive the exact plan takes at host 32
/// (`lane_exact::exact_wanted`), translated with and without `VICTORY_EXACT_REGIONS=1`; where
/// the module differs, its census both ways and the translation A/B (`wg_ab.rs`, `ARCHDIFF_SEEDS`
/// seeds, default 2) at hosts 32 and 64.
#[test]
fn exact_regions_sweep() {
    let (Some(data), Some(_)) = (archive::open(), std::env::var_os("ARCHDIFF_EXACT")) else { return };
    let seeds = std::env::var("ARCHDIFF_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(2u64);
    let (mut planned, mut changed, mut bad) = (0, 0, Vec::new());
    let name = |on: bool| if on { "regions" } else { "default" };
    for e in archive::compute(&data, "", usize::MAX) {
        let wanted = side("default", 32, || {
            victory_shader::spill::build(&e.program).is_ok_and(|p| crate::emitter::lane_exact_wanted(&e.program, &p))
        });
        if !wanted {
            continue;
        }
        planned += 1;
        let translate = |on: bool| side(name(on), 32, || crate::driver::translate_program(&e.program));
        let (Ok(off), Ok(on)) = (translate(false), translate(true)) else { continue };
        if off.spirv == on.spirv {
            continue;
        }
        changed += 1;
        let (a, b) = (census(&off.spirv), census(&on.spirv));
        let ok = crate::validate::validate(&on.spirv).reason().is_none();
        println!("{} {} insts {}->{} lds {}->{} barriers {}->{} valid {ok}", e.hash, e.name, a[0], b[0], a[6], b[6], a[7], b[7]);
        for host in [32u32, 64] {
            for seed in 7..7 + seeds {
                let v = super::wg_ab::translated_ab(&e.program, seed, host, &|on| side(name(on), host, || ()));
                println!("  ab host {host} seed {seed}: {}", format!("{v:?}").chars().take(200).collect::<String>());
                if matches!(v, super::wg::WgVerdict::Mismatch(_)) || !ok {
                    bad.push(format!("{} host {host} seed {seed}", e.hash));
                }
            }
        }
    }
    println!("exact plan: {planned} programs, {changed} changed by VICTORY_EXACT_REGIONS; mismatches {bad:?}");
}
