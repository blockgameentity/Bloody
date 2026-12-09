//! Translating a container must give the same bytes in every process: the
//! pipeline cache and the shader cache key on them. `std`'s hash maps reseed
//! per process, so the check runs the translation in two fresh child
//! processes (re-executing this test binary) and compares their output.
//!
//! Skipped without the title's `shaders.rpf`.
use std::path::Path;
use std::process::Command;

use victory_shader::native::HwStage;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::{names::hash16, sources::sources};

const RPF: &str = "/home/desu/gta6/GTA6.Xbox.v1.0.2.1-CYBERLEEK/shaders.rpf";
const CHILD: &str = "VICTORY_DETERMINISM_CHILD";
/// Containers with at most this much console code (keeps the test short).
const MAX_CODE: usize = 6000;
/// How many such containers are translated (every k-th of the sorted list).
const SAMPLE: usize = 160;

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

/// `<hash> <len> <fnv>` per sampled container, sorted by hash.
fn translate_sample() -> Vec<String> {
    let data = std::fs::read(RPF).expect("shaders.rpf");
    let mut found: Vec<(String, Vec<u8>)> = sources(&data)
        .iter()
        .filter_map(|s| s.bytes())
        .filter(|b| b.len() < 40_000)
        .map(|b| (hash16(&b), b.into_owned()))
        .collect();
    found.sort();
    let mut picked = Vec::new();
    for (h, bytes) in found {
        let Ok(c) = Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(FourCC::DXIL) else { continue };
        let Ok(progs) = native_programs(dxil.data) else { continue };
        let Some(p) = progs
            .into_iter()
            .find(|p| matches!(p.stage, HwStage::Cs | HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Gs))
        else {
            continue;
        };
        if p.code.len() > MAX_CODE {
            continue;
        }
        picked.push((h, p));
    }
    let step = (picked.len() / SAMPLE).max(1);
    picked
        .iter()
        .step_by(step)
        .map(|(h, p)| match victory_spirv_emit::driver::translate_with(p, false) {
            Ok(t) => format!("{h} {} {:016x}", t.spirv.len(), fnv(&t.spirv)),
            Err(e) => format!("{h} refused {e}"),
        })
        .collect()
}

fn child_run(test: &str) -> String {
    let out = Command::new(std::env::current_exe().unwrap())
        .args([test, "--exact", "--nocapture", "--test-threads", "1"])
        .env(CHILD, "1")
        .output()
        .expect("spawn child");
    assert!(out.status.success(), "child failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.strip_prefix("DETERM "))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn same_bytes_in_two_fresh_processes() {
    if !Path::new(RPF).exists() {
        eprintln!("skipped: {RPF} is absent");
        return;
    }
    let me = "same_bytes_in_two_fresh_processes";
    if std::env::var_os(CHILD).is_some() {
        for l in translate_sample() {
            println!("DETERM {l}");
        }
        return;
    }
    let (a, b) = (child_run(me), child_run(me));
    let n = a.lines().count();
    assert!(n >= 50, "only {n} containers were translated");
    assert!(a.lines().any(|l| !l.contains("refused")), "everything was refused");
    for (x, y) in a.lines().zip(b.lines()) {
        assert_eq!(x, y, "the two processes translated a container differently");
    }
    assert_eq!(a, b);
}
