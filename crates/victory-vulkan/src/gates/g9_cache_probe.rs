//! G9: a cache-only compute create (`FAIL_ON_PIPELINE_COMPILE_REQUIRED`)
//! answers from the cache on this driver, and refuses what it has never seen.
//!
//! The giant-compute fast path (`victory-gpu`'s `giant_probe`) relies on two
//! things the spec allows but does not promise: that the flag is not part of
//! the driver's cache key (a pipeline made without it is found with it), and
//! that a never-seen module answers `VK_PIPELINE_COMPILE_REQUIRED` promptly
//! instead of compiling. Both are checked through the backend's own
//! [`Pipeline::compute`] / [`Pipeline::compute_cached`], with a module made
//! unique per run (a salt from the clock), so neither our cache file nor
//! NVIDIA's disk cache (`~/.cache/nvidia`) can already hold it. A fresh empty
//! `VkPipelineCache` is probed too: a hit there says the driver also reads
//! its own disk cache (informational, not part of the verdict).
//!
//! `VICTORY_G9_SALT=<n>` fixes the module across runs (run it twice: the
//! second run's fresh-cache probe answers whether the disk cache serves it).
//!
//! No submission. `scripts/gpu env VICTORY_GATES=G9 cargo nextest run -p victory-vulkan g9_ --no-capture`
//! (verdict: the `GATE G9 ...` line).

use std::time::Instant;

use ash::vk;

use super::{glsl, opted_in, say};
use crate::device::{Device, ShaderModule};
use crate::pipeline::{Layout, Pipeline, Probe, probe_supported};

fn source(salt: u32) -> String {
    format!(
        "#version 450\nlayout(local_size_x = 64) in;\nshared uint s[64];\n\
         void main() {{ s[gl_LocalInvocationIndex] = gl_LocalInvocationIndex * {salt}u + {}u; barrier(); }}\n",
        salt ^ 0x5bd1_e995
    )
}

fn module(device: &Device, salt: u32) -> Option<ShaderModule> {
    let words = glsl(&source(salt), "comp")?;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    Some(device.shader_module(&bytes).expect("a valid compute module"))
}

fn empty_cache(device: &Device) -> vk::PipelineCache {
    // SAFETY: a plain empty cache on a live device, destroyed below.
    unsafe { device.device().create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
        .expect("an empty pipeline cache")
}

/// `hit`/`miss`/`unsupported` and the milliseconds the probe took.
fn probe(device: &Device, layout: &Layout, m: &ShaderModule, cache: vk::PipelineCache) -> (&'static str, f64) {
    let t = Instant::now();
    let answer = match Pipeline::compute_cached(device, layout, m, cache).expect("the probe is answered") {
        Probe::Hit(_) => "hit",
        Probe::Miss => "miss",
        Probe::Unsupported => "unsupported",
    };
    (answer, t.elapsed().as_secs_f64() * 1e3)
}

#[test]
fn g9_cache_only_compute_create() {
    if !opted_in("G9") {
        say("G9", "SKIP", "opt-in: VICTORY_GATES=G9");
        return;
    }
    let device = match crate::device::create(c"g9_cache_probe", &[]) {
        Ok(Some(device)) => device,
        Ok(None) => return say("G9", "SKIP", "no Vulkan device"),
        Err(e) => panic!("the device refused to be created: {e}"),
    };
    if !probe_supported(&device) {
        return say("G9", "SKIP", "no pipelineCreationCacheControl (or pipeline binaries active)");
    }
    let layout = Layout::new(&device).expect("the default layout");
    // `VICTORY_G9_SALT=<n>` repeats a module across processes: a second run's
    // fresh-cache probe then says whether the driver's disk cache serves it.
    let fixed = std::env::var("VICTORY_G9_SALT").ok().and_then(|s| s.parse::<u32>().ok());
    let clock = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |d| d.subsec_nanos() ^ d.as_secs() as u32)
    };
    let salt = fixed.unwrap_or_else(clock) | 1;
    let (Some(seen), Some(never)) = (module(&device, salt), module(&device, salt.wrapping_add(2))) else {
        return say("G9", "SKIP", "no glslangValidator");
    };
    let cache = empty_cache(&device);
    let (before, before_ms) = probe(&device, &layout, &seen, cache);
    let t = Instant::now();
    let made = Pipeline::compute(&device, &layout, &seen, cache).expect("the cold compile");
    let compile_ms = t.elapsed().as_secs_f64() * 1e3;
    drop(made);
    let (after, after_ms) = probe(&device, &layout, &seen, cache);
    let (unseen, unseen_ms) = probe(&device, &layout, &never, cache);
    let fresh = empty_cache(&device);
    let (fresh_seen, fresh_ms) = probe(&device, &layout, &seen, fresh);
    let (null_seen, null_ms) = probe(&device, &layout, &seen, vk::PipelineCache::null());
    // What a run does: the cache's bytes saved, a new cache made from them
    // (`vk_cache` loads `compute/pipeline.cache` this way at start).
    // SAFETY: a cache made above on this device, not in use.
    let data = unsafe { device.device().get_pipeline_cache_data(cache) }.expect("the cache's bytes");
    let info = vk::PipelineCacheCreateInfo::default().initial_data(&data);
    // SAFETY: bytes this driver just wrote for this device.
    let loaded = unsafe { device.device().create_pipeline_cache(&info, None) }.expect("a cache from saved bytes");
    let (saved_seen, saved_ms) = probe(&device, &layout, &seen, loaded);
    // SAFETY: the caches were made above and no create is using them.
    unsafe {
        for c in [cache, fresh, loaded] {
            device.device().destroy_pipeline_cache(c, None);
        }
    }
    // A fixed salt may already be in the driver's disk cache from an earlier run.
    let pass = (before == "miss" || fixed.is_some()) && after == "hit" && saved_seen == "hit" && unseen == "miss";
    say(
        "G9",
        if pass { "PASS" } else { "FAIL" },
        &format!(
            "salt={salt:#x} before-compile={before} ({before_ms:.2} ms) cold compile {compile_ms:.2} ms, \
             same cache after={after} ({after_ms:.2} ms), saved+reloaded cache ({} B)={saved_seen} ({saved_ms:.2} ms), never-seen={unseen} ({unseen_ms:.2} ms); \
             fresh empty cache={fresh_seen} ({fresh_ms:.2} ms), null cache={null_seen} ({null_ms:.2} ms) \
             [hit there = the driver's own disk cache serves the probe]",
            data.len()
        ),
    );
    assert!(pass, "a cache-only create must miss before and hit after a compile, and miss on a new module");
}
