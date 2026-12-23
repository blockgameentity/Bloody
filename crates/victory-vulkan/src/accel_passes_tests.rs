//! The passes on the CPU: valid SPIR-V, the words are the sources', and the
//! push constants are where the GLSL reads them. Their GPU results are the
//! device gate's to compare with `dxr_vk` (GRT).

use super::*;

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("victory-accel-passes-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Runs a tool of the dev shell; `None` when it is not installed.
fn run(tool: &str, args: &[&std::ffi::OsStr]) -> Option<std::process::Output> {
    std::process::Command::new(tool).args(args).output().ok()
}

#[test]
fn every_pass_validates_for_vulkan_1_2() {
    for pass in ALL {
        assert_eq!(pass.words[0], 0x0723_0203, "{}: SPIR-V magic", pass.name);
        let file = scratch(&format!("{}.spv", pass.name));
        std::fs::write(&file, bytes(pass.words)).unwrap();
        let Some(out) = run("spirv-val", &["--target-env".as_ref(), "vulkan1.2".as_ref(), file.as_os_str()]) else {
            eprintln!("spirv-val not installed: {} not validated", pass.name);
            continue;
        };
        assert!(out.status.success(), "{}: {}", pass.name, String::from_utf8_lossy(&out.stderr));
    }
}

#[test]
fn the_words_are_the_sources() {
    for pass in ALL {
        let src = scratch(&format!("{}.comp", pass.name));
        let spv = scratch(&format!("{}.fresh.spv", pass.name));
        std::fs::write(&src, pass.source).unwrap();
        let args = ["-V".as_ref(), "--target-env".as_ref(), "vulkan1.2".as_ref(), src.as_os_str(), "-o".as_ref(), spv.as_os_str()];
        let Some(out) = run("glslangValidator", &args) else {
            eprintln!("glslangValidator not installed: {} not recompiled", pass.name);
            continue;
        };
        assert!(out.status.success(), "{}: {}", pass.name, String::from_utf8_lossy(&out.stdout));
        let fresh = std::fs::read(&spv).unwrap();
        // The generator word (glslang's version) may differ; the module may not.
        let (fresh, ours) = (&fresh[..], bytes(pass.words));
        assert_eq!(fresh.len(), ours.len(), "{}: regenerate accel_passes/{}_spv.rs", pass.name, pass.name);
        assert_eq!((&fresh[..8], &fresh[12..]), (&ours[..8], &ours[12..]), "{}: regenerate", pass.name);
    }
}

#[test]
fn push_constants_are_in_the_glsl_order() {
    use std::mem::offset_of;
    for pass in ALL {
        assert_eq!(pass.push_bytes, if pass.name == "instances" { 40 } else { 32 }, "{}", pass.name);
    }
    assert_eq!(
        [offset_of!(PackedIndexArgs, src), offset_of!(PackedIndexArgs, dst), offset_of!(PackedIndexArgs, bytes)],
        [0, 8, 16]
    );
    assert_eq!([offset_of!(PackedIndexArgs, vertices), offset_of!(PackedIndexArgs, swap)], [24, 28]);
    assert_eq!([offset_of!(QuantisedArgs, dst), offset_of!(QuantisedArgs, vertices)], [16, 24]);
    assert_eq!([offset_of!(InstancesArgs, table), offset_of!(InstancesArgs, entries)], [16, 28]);
    assert_eq!(offset_of!(InstancesArgs, stats), 32);
    // The GLSL blocks declare the same members in the same order.
    for (pass, members) in [
        (PACKED_INDEX, &["src", "dst", "bytes", "triangles", "vertices", "swap"][..]),
        (QUANTISED, &["header", "src", "dst", "vertices", "stride"][..]),
        (INSTANCES, &["src", "dst", "table", "count", "entries", "stats"][..]),
    ] {
        let block = pass.source.split("uniform Args {").nth(1).and_then(|s| s.split("} a;").next()).unwrap();
        let names: Vec<&str> = block
            .lines()
            .filter_map(|l| l.split("//").next()?.trim().strip_suffix(';')?.split_whitespace().last())
            .collect();
        assert_eq!(names, members, "{}", pass.name);
    }
}

#[test]
fn group_and_output_sizes() {
    assert_eq!((groups(0), groups(1), groups(64), groups(65)), (0, 1, 1, 2));
    assert_eq!((packed_index_out_bytes(1), packed_index_out_bytes(2), packed_index_out_bytes(3)), (12, 12, 24));
}
