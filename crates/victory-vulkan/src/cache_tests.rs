//! Two writers of one cache file keep each other's pipelines (`cache_merge`),
//! on the real driver when there is one.
//!
//! Each `Cache::open` here stands for a process (a game load, a warm, a
//! replay): its own `VkPipelineCache`, loaded from the file at open, saved
//! later. Writer A opens, writer B opens, A compiles X and saves, B compiles Y
//! and saves. With a plain write-and-rename B's file holds only Y; merged, a
//! third open answers both X and Y from the cache alone
//! (`Pipeline::compute_cached`). Modules are made unique per run, so no other
//! cache can be what answers.

use crate::cache::Cache;
use crate::device::{Device, ShaderModule};
use crate::pipeline::{Layout, Pipeline, Probe, probe_supported};

fn device() -> Option<Device> {
    match crate::device::create(c"cache_tests", &[]) {
        Ok(Some(device)) => Some(device),
        Ok(None) => {
            eprintln!("no Vulkan device here; skipping");
            None
        }
        Err(e) => panic!("the device refused to be created: {e}"),
    }
}

fn module(device: &Device, salt: u32) -> Option<ShaderModule> {
    let source = format!(
        "#version 450\nlayout(local_size_x = 32) in;\nshared uint s[32];\n\
         void main() {{ s[gl_LocalInvocationIndex] = gl_LocalInvocationIndex ^ {salt}u; barrier(); }}\n"
    );
    let words = crate::gates::glsl(&source, "comp")?;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    Some(device.shader_module(&bytes).expect("a valid compute module"))
}

fn cached(device: &Device, layout: &Layout, m: &ShaderModule, cache: &Cache) -> bool {
    matches!(Pipeline::compute_cached(device, layout, m, cache.handle()), Ok(Probe::Hit(_)))
}

#[test]
fn two_writers_of_one_cache_file_both_keep_their_pipelines() {
    let Some(device) = device() else { return };
    if !probe_supported(&device) {
        eprintln!("no cache-only create on this device; skipping");
        return;
    }
    let layout = Layout::new(&device).expect("the default layout");
    let salt = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(7, |d| d.subsec_nanos())
        | 1;
    let (Some(x), Some(y)) = (module(&device, salt), module(&device, salt.wrapping_add(2))) else {
        eprintln!("no glslangValidator; skipping");
        return;
    };
    let dir = tempfile::tempdir().expect("a temporary directory");
    let a = Cache::open(&device, dir.path()).expect("writer A");
    let b = Cache::open(&device, dir.path()).expect("writer B");
    drop(Pipeline::compute(&device, &layout, &x, a.handle()).expect("X compiles"));
    assert!(a.save().expect("A saves"), "A had something new to write");
    drop(Pipeline::compute(&device, &layout, &y, b.handle()).expect("Y compiles"));
    assert!(b.save().expect("B saves"), "B had something new to write");
    let c = Cache::open(&device, dir.path()).expect("a later reader");
    let (has_x, has_y) = (cached(&device, &layout, &x, &c), cached(&device, &layout, &y, &c));
    eprintln!("after A then B saved: X {has_x}, Y {has_y}");
    assert!(has_y, "the last writer's pipeline is in the file");
    assert!(has_x, "the first writer's pipeline survived the second writer's save");
    // A's next save (nothing new of its own) must not drop B's pipeline.
    assert!(!a.save().expect("A saves again"), "nothing new: no write");
    let d = Cache::open(&device, dir.path()).expect("another reader");
    assert!(cached(&device, &layout, &x, &d) && cached(&device, &layout, &y, &d));
}
