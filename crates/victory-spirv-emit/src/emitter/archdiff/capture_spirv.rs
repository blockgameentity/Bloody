//! The SPIR-V a capture kept for its pipelines, for `spirv-dis`.
//!
//! `ARCHDIFF_CAPTURE=<frame.vcap> ARCHDIFF_SPV=<hash or name needle> ARCHDIFF_DUMP=<dir>
//! cargo nextest run -p victory-spirv-emit capture_spirv --run-ignored all --no-capture`:
//! every stage of every pipeline whose label or stage hash contains the needle, as
//! `<dir>/<pipeline>-<stage>-<hash>.spv`, plus the pipeline's attachment formats.

use std::fs::File;

use victory_vulkan::capture::Opened;

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE, ARCHDIFF_SPV and ARCHDIFF_DUMP"]
fn capture_spirv() {
    let var = |n: &str| std::env::var(n).ok();
    let (Some(path), Some(needle), Some(dir)) = (var("ARCHDIFF_CAPTURE"), var("ARCHDIFF_SPV"), var("ARCHDIFF_DUMP")) else {
        return;
    };
    let mut open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let pipelines = open.meta.pipelines.clone();
    let mut seen = std::collections::HashSet::new();
    for p in pipelines.iter().filter(|p| p.label.contains(&needle) || p.stages.iter().any(|s| s.hash.contains(&needle))) {
        println!("pipeline {:#x} {} colours {:?} depth {:?}\n  state {}", p.handle, p.label, p.color_formats, p.depth_format, p.state);
        for s in &p.stages {
            if !seen.insert(s.spirv.clone()) {
                continue;
            }
            let Ok(bytes) = open.blob(&s.spirv) else {
                println!("  {} {}: no blob", s.stage, s.hash);
                continue;
            };
            let out = format!("{dir}/{:x}-{}-{}.spv", p.handle, s.stage, s.hash);
            std::fs::write(&out, &bytes).expect("write");
            println!("  {} {}: {} B -> {out}", s.stage, s.hash, bytes.len());
        }
    }
}
