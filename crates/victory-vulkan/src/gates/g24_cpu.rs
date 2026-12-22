//! The CPU side of G24, with no device: the address plan stays inside the reservation and the
//! transform it dispatches validates.

use std::collections::HashSet;
use std::process::Command;

use super::g24_plan::{DST, OBJECT, WORDS, bar1_used, bounded, remapped, sample, slot};
use super::g1_placed::TRANSFORM;
use super::glsl;

#[test]
fn g24_plan_places_every_object_once_and_stays_in_bounds() {
    for n in [1_u64, 2, 3, 7, 16, 2048, 4096, 8192] {
        for f in [slot, remapped] {
            let seen: HashSet<u64> = (0..n).map(|i| f(i, n)).collect();
            assert_eq!(seen.len() as u64, n, "a permutation of {n}");
            assert!(seen.iter().all(|&s| s < n));
        }
        assert!(sample(n, 16).all(|i| i < n));
        assert_eq!(sample(n, 16).collect::<HashSet<_>>().len() as u64, n.min(16));
    }
    // Source half and destination half are disjoint and inside one object.
    assert_eq!(u64::from(WORDS) * 8, DST);
    assert_eq!(DST + u64::from(WORDS) * 8, OBJECT);
    // The dispatch of `run_transform` covers every word; the shader's test clips the rest.
    assert!(u64::from(WORDS.div_ceil(256)) * 256 >= u64::from(WORDS));
    assert_eq!(bounded(None, 5, 1, 9), 5);
    assert_eq!(bounded(Some("100"), 5, 1, 9), 9);
}

#[test]
fn g24_reads_bar1_usage_from_nvidia_smi() {
    let text = "    FB Memory Usage\n        Total : 24564 MiB\n        Used : 2000 MiB\n    BAR1 Memory Usage\n        Total : 32768 MiB\n        Used  : 17 MiB\n        Free : 1 MiB\n";
    assert_eq!(bar1_used(text), Some(17));
    assert_eq!(bar1_used("nothing"), None);
}

#[test]
fn g24_shader_validates() {
    let Some(words) = glsl(TRANSFORM, "comp") else { return };
    let path = std::env::temp_dir().join(format!("victory-g24-{}.spv", std::process::id()));
    let bytes: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();
    if let Ok(out) = Command::new("spirv-val").args(["--target-env", "vulkan1.4"]).arg(&path).output() {
        assert!(out.status.success(), "spirv-val: {}", String::from_utf8_lossy(&out.stderr));
    }
    let _ = std::fs::remove_file(path);
}
