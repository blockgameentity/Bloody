//! `XboxBvhBuilder.dll`'s 52 compute programs (the console's acceleration-structure
//! builder) against the reference ISA: the DLL holds them as raw containers, the title's
//! `shaders.rpf` does not.
//!
//! `ARCHDIFF_DLL=<path>` (default the title's own), `ARCHDIFF_HASH=<hex>[,..]` for a subset.

use victory_shader::native::{HwStage, NativeProgram, native_programs};
use victory_shader::{Container, FourCC};

const DLL: &str = "/home/desu/gta6/GTA6.Xbox.v1.0.2.1-CYBERLEEK/XboxBvhBuilder.dll";

/// Every compute program of the DLL, `(file offset, hash, program)`.
pub(super) fn builder_programs() -> Vec<(usize, String, NativeProgram)> {
    let path = std::env::var("ARCHDIFF_DLL").unwrap_or_else(|_| DLL.to_owned());
    let Ok(data) = std::fs::read(path) else { return Vec::new() };
    let wanted = std::env::var("ARCHDIFF_HASH").ok();
    let mut out = Vec::new();
    for at in 0..data.len().saturating_sub(0x1c) {
        if &data[at..at + 4] != b"DXBC" {
            continue;
        }
        let size = u32::from_le_bytes(data[at + 0x18..at + 0x1c].try_into().unwrap()) as usize;
        let Some(bytes) = data.get(at..at + size) else { continue };
        let Ok(container) = Container::parse(bytes) else { continue };
        let Some(dxil) = container.part(FourCC::DXIL) else { continue };
        let Ok(programs) = native_programs(dxil.data) else { continue };
        let hash = super::archive::hash16(bytes);
        if wanted.as_ref().is_some_and(|w| !w.split(',').any(|h| hash.starts_with(h))) {
            continue;
        }
        if let Some(p) = programs.into_iter().find(|p| p.stage == HwStage::Cs) {
            out.push((at, hash, p));
        }
    }
    out
}

#[test]
fn builder_layouts() {
    for (at, hash, p) in builder_programs() {
        let victory_shader::native::StageIo::Cs(cs) = &p.io else { continue };
        let list = victory_shader::gfx10::decode(&p.code).unwrap();
        let mut ops = std::collections::BTreeMap::new();
        for i in &list {
            let n = i.name().unwrap_or("?");
            if ["store", "atomic", "ds_", "s_barrier", "s_getpc", "bvh", "s_load", "image", "s_sendmsg"].iter().any(|k| n.contains(k)) {
                *ops.entry(n.to_owned()).or_insert(0) += 1;
            }
        }
        println!("{at:#x} {hash} threads {:?} user {} wave64={} insts {} spilled={} layout={:?}", cs.threads, cs.user_sgprs(), p.wave64, list.len(), victory_shader::spill::is_spilled(&p), p.layout.iter().map(|e| (e.root, e.slot, e.user_data, e.sgprs)).collect::<Vec<_>>());
        println!("    {ops:?}");
    }
}

/// Every program, one invocation at a time (lanes 0 and 5) and as a whole workgroup, on
/// `ARCHDIFF_SEEDS` seeds: stores and registers must match the console reference.
#[test]
fn builder_programs_match_the_reference() {
    let seeds: u64 = std::env::var("ARCHDIFF_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let host = std::env::var("ARCHDIFF_HOST").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let mut tally = std::collections::BTreeMap::new();
    for (at, hash, p) in builder_programs() {
        let mut lines = Vec::new();
        for seed in 7..7 + seeds {
            for lane in [0usize, 5] {
                match super::run::compare(&p, seed, lane) {
                    super::run::Verdict::Match { stores, .. } => lines.push(format!("lane{lane} ok stores={stores}")),
                    super::run::Verdict::Mismatch(m) => lines.push(format!("lane{lane} MISMATCH {:?}", &m[..m.len().min(3)])),
                    super::run::Verdict::Skip(why) => lines.push(format!("lane{lane} skip {why}")),
                }
            }
            if std::env::var_os("ARCHDIFF_NO_WG").is_none() {
                match super::wg::compare(&p, seed, host, Some(&Default::default())) {
                    super::wg::WgVerdict::Match { stores, .. } => lines.push(format!("wg ok stores={stores}")),
                    super::wg::WgVerdict::Mismatch(m) => lines.push(format!("wg MISMATCH {:?}", &m[..m.len().min(3)])),
                    super::wg::WgVerdict::Skip(why) => lines.push(format!("wg skip {why}")),
                }
            }
        }
        for l in &lines {
            *tally.entry(l.split(' ').nth(1).unwrap_or("?").to_owned()).or_insert(0usize) += 1;
        }
        println!("BVH {at:#x} {hash}: {}", lines.join(" | "));
    }
    println!("tally {tally:?}");
}

/// `ARCHDIFF_HASH=<hex> ARCHDIFF_BVH_FIRST=1`: the listing, and the first instruction after
/// which a prefix of the program differs (`ARCHDIFF_LANE=wg` compares whole workgroups).
#[test]
fn builder_first_divergence() {
    if std::env::var_os("ARCHDIFF_BVH_FIRST").is_none() {
        return;
    }
    let lane = std::env::var("ARCHDIFF_LANE").unwrap_or_else(|_| "0".into());
    for (at, hash, p) in builder_programs() {
        let list = victory_shader::gfx10::decode(&p.code).unwrap();
        println!("== {at:#x} {hash}");
        for i in &list {
            println!("{:5x}  {}", i.offset, i.text(p.wave64));
        }
        for k in 0..list.len() {
            let cut = super::archive::end_after(&p, &list, k);
            let live = super::archive::read_after(&p, list[k].offset);
            let bad = if lane == "wg" {
                match super::wg::compare(&cut, 7, 32, Some(&live)) {
                    super::wg::WgVerdict::Mismatch(m) => Some(m).map(|m| m.into_iter().filter(|c| c.0.starts_with("mem:") || c.0.contains(" V(")).collect::<Vec<_>>()).filter(|m| !m.is_empty()).map(|m| format!("{m:?}")),
                    _ => None,
                }
            } else {
                match super::run::compare_live(&cut, 7, lane.parse().unwrap(), Some(&live)) {
                    super::run::Verdict::Mismatch(m) => Some(format!("{m:?}")),
                    _ => None,
                }
            };
            if let Some(m) = bad {
                println!("first mismatch after #{k} {:#x} {}: {m:.600}", list[k].offset, list[k].text(p.wave64));
                break;
            }
        }
    }
}
