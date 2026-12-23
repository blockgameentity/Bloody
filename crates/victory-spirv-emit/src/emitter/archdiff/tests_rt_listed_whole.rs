//! Each program of `rt_sites::cut::listed::VERIFIED`, translated whole under the
//! switch, so by the cut the translator itself takes for it.

use victory_shader::rt_sites::cut::listed;
use victory_shader::spv_features::{self, support};

use crate::validate::{Validity, validate};

#[test]
#[ignore = "reads the title's shaders.rpf"]
fn rt_listed_programs_translate_whole() {
    // nextest runs the test in a process of its own.
    unsafe { std::env::set_var("VICTORY_BVH_RAY_QUERY", "1") };
    spv_features::set_device(support::NVIDIA_4090 | support::RAY_QUERY);
    let data = crate::emitter::archdiff::archive::open().expect("shaders.rpf (ARCHDIFF_ARCHIVE)");
    let mut left: Vec<u64> = listed::VERIFIED.iter().map(|v| v.2).collect();
    for e in crate::emitter::archdiff::archive::compute(&data, "", usize::MAX) {
        let ours = u64::from_str_radix(&e.hash, 16).expect("hex");
        if !left.contains(&ours) {
            continue;
        }
        // The key is the one the translator looks the program up by.
        let index = listed::verified(&e.program).expect("a VERIFIED key matches its program");
        assert_eq!(listed::VERIFIED[index].2, ours);
        let cut = e.program.ray_query_cut().unwrap_or_else(|| panic!("{}: not cut", e.hash));
        let (module, _) = crate::driver::translate_with_registers(&e.program).unwrap_or_else(|why| panic!("{}: {why}", e.hash));
        match validate(&module) {
            Validity::Invalid(why) => panic!("{}: {why}", e.hash),
            Validity::Valid => eprintln!("{}: {} walks, {} bytes, valid", e.hash, cut.wired.len(), module.len()),
            _ => eprintln!("{}: {} walks, {} bytes, not checked", e.hash, cut.wired.len(), module.len()),
        }
        left.retain(|h| *h != ours);
    }
    assert!(left.is_empty(), "not in the archive: {left:x?}");
}
