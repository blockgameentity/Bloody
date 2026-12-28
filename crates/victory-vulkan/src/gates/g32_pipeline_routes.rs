//! G32: which way of making a pipeline leaves the least host memory per live pipeline.
//!
//! G18 and G20 leave this open: G20 never uses the store or a cache, G18 never uses a cache and its library parts never
//! come from the store, and neither says what the bytes are. Here each route is made the way a run makes it
//! (`Pipeline::compute`, `pipeline_library`), one route a test, so under nextest one route a process. Each prints
//! `GATE G32 ROUTE <route> ...`: KiB per object, copies of the driver's 2 MiB dictionary, ms per create.
//!
//! Run one at a time, on the GPU lock (`VICTORY_G14_SPV_CACHE` = a SPIR-V folder that exists):
//! `scripts/gpu env VICTORY_GATES=G32 __GL_SHADER_DISK_CACHE=0 VICTORY_G14_SPV_CACHE=<dir> cargo nextest run
//! -p victory-vulkan -j 1 g32_ --no-capture`. `VICTORY_G32_N` = objects a route (48).
//! `VICTORY_G32_DISK_CACHE=1` instead of `__GL_SHADER_DISK_CACHE=0`: the driver's disk cache is on, as in a game load, in an
//! empty folder of each route's own. With `VICTORY_SHADER_STATS=1` the
//! creates also carry the statistics capture flag. `g32_parts_destroyed_under_links` is the class that crashed the driver
//! twice in a run: it needs `VICTORY_G32_DESTROY_PARTS=1` too, and goes last.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use ash::vk;

use super::g14_spv::load_real;
use super::g20_driver_host_mem::unique;
use super::g32_memory::{DICT, Reading, dictionaries, reading, share_pages};
use super::{opted_in, say};
use crate::device::{Device, ShaderModule};
use crate::pipeline::{Layout, Pipeline, Probe, Stage};
use crate::pipeline_binary::{self, Outcome, Shared};
use crate::pipeline_library as lib;

const VS: &str = "5fdfc8d9993a7b3b";
const PS: &str = "a65d3d1c7388e353";
const CS: &str = "02e29c340c3814a6";

struct Rig {
    layout: Layout,
    dev: Device,
    dir: tempfile::TempDir,
    n: usize,
}

/// The device with the binary store on or off, or `None` after a SKIP line.
fn rig(store: bool) -> Option<Rig> {
    if !opted_in("G32") {
        say("G32", "SKIP", "opt-in: VICTORY_GATES=G32 (set __GL_SHADER_DISK_CACHE=0)");
        return None;
    }
    let own_disk_cache = std::env::var("VICTORY_G32_DISK_CACHE").as_deref() == Ok("1");
    if !own_disk_cache && std::env::var("__GL_SHADER_DISK_CACHE").as_deref() != Ok("0") {
        say("G32", "SKIP", "set __GL_SHADER_DISK_CACHE=0: the driver's disk cache would answer every create");
        return None;
    }
    let dir = tempfile::tempdir().expect("a temporary directory");
    if own_disk_cache {
        // SAFETY: as below. An empty cache of this route's own: no create of another route or run answers this one's.
        unsafe {
            std::env::set_var("__GL_SHADER_DISK_CACHE", "1");
            std::env::set_var("__GL_SHADER_DISK_CACHE_PATH", dir.path().join("gl"));
        }
        std::fs::create_dir_all(dir.path().join("gl")).expect("the driver's cache folder");
    }
    // SAFETY: nextest runs this test alone in its process, and nothing has started a thread yet.
    unsafe {
        std::env::set_var("VICTORY_PIPELINE_STORE", if store { "binary" } else { "cache" });
        std::env::set_var("VICTORY_PIPELINE_BINARY_DIR", dir.path().join("binaries"));
    }
    // The malloc settings of a run: a freed big block goes back at once.
    let _ = victory_core::arena::limit_arenas();
    let dev = match crate::device::create(c"g32_pipeline_routes", &[]) {
        Ok(Some(d)) => d,
        Ok(None) => {
            say("G32", "SKIP", "no Vulkan device");
            return None;
        }
        Err(e) => panic!("device: {e}"),
    };
    if pipeline_binary::active(&dev) != store {
        say("G32", "SKIP", "the binary store is not in the state this route needs (no VK_KHR_pipeline_binary, or not under nextest)");
        return None;
    }
    let layout = Layout::new(&dev).expect("layout");
    let n = std::env::var("VICTORY_G32_N").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0).unwrap_or(48);
    Some(Rig { layout, dev, dir, n })
}

/// What the store holds for `n` objects: an entry with the driver's dictionary is over 2 MiB.
fn store_bytes(r: &Rig, route: &str, n: usize) {
    fn total(p: &std::path::Path) -> u64 {
        let Ok(dir) = std::fs::read_dir(p) else { return p.metadata().map_or(0, |m| m.len()) };
        dir.flatten().map(|e| total(&e.path())).sum()
    }
    let bytes = total(&r.dir.path().join("binaries"));
    say("G32", "ROUTE", &format!("{route} | store entries hold {} KiB each", bytes / 1024 / n as u64));
}

fn spirv(hash: &str) -> Option<Vec<u8>> {
    load_real(hash).map_err(|e| say("G32", "SKIP", &format!("no translated module (VICTORY_G14_SPV_CACHE): {e}"))).ok().map(|(m, _)| m)
}

fn count(name: &str) -> u64 {
    pipeline_binary::counts().iter().find(|(k, _)| *k == name).map_or(0, |(_, v)| *v)
}

/// Prints what changed since `from`, per object, and answers the new reading.
fn row(route: &str, what: &str, from: Reading, n: usize, ms: f64) -> Reading {
    let copies = dictionaries().map_or(-1, |d| d.len() as i64);
    let now = reading();
    let per = |a: u64, b: u64| (a as i64 - b as i64) / n as i64 / 1024;
    let text = format!(
        "{route} | {what} | n={n} malloc {:+} KiB each, anon {:+} KiB each | dictionary copies {copies} | {:.2} ms each",
        per(now.malloc, from.malloc),
        per(now.anon, from.anon),
        ms / n as f64
    );
    say("G32", "ROUTE", &text);
    now
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

fn computes(r: &Rig, cs: &[u8], cache: vk::PipelineCache) -> Vec<Pipeline> {
    (0..r.n)
        .map(|i| {
            let module = r.dev.shader_module(&unique(cs, i as u32)).expect("module");
            Pipeline::compute(&r.dev, &r.layout, &module, cache).expect("a compute pipeline")
        })
        .collect()
}

/// The parts of `r.n` graphics pipelines: the two interfaces, then pre-raster and fragment parts.
struct Parts {
    input: Pipeline,
    output: Pipeline,
    pre: Vec<Pipeline>,
    frag: Vec<Pipeline>,
}

fn parts(r: &Rig, vs: &[u8], ps: &[u8], cache: vk::PipelineCache) -> Parts {
    let input = lib::vertex_input(&r.dev, None, cache).expect("vertex input");
    let output = lib::fragment_output(&r.dev, &[vk::Format::R16G16B16A16_SFLOAT], None, cache).expect("fragment output");
    let (mut pre, mut frag) = (Vec::new(), Vec::new());
    for i in 0..r.n as u32 {
        let v = r.dev.shader_module(&unique(vs, i)).expect("module");
        let p = r.dev.shader_module(&unique(ps, i)).expect("module");
        pre.push(lib::pre_raster(&r.dev, &r.layout, &[Stage { stage: vk::ShaderStageFlags::VERTEX, module: &v }], cache).expect("pre-raster part"));
        frag.push(lib::fragment_shader(&r.dev, &r.layout, &Stage { stage: vk::ShaderStageFlags::FRAGMENT, module: &p }, cache).expect("fragment part"));
    }
    Parts { input, output, pre, frag }
}

fn links(r: &Rig, p: &Parts) -> Vec<Pipeline> {
    (0..r.n)
        .map(|i| lib::link(&r.dev, &r.layout, &[&p.input, &p.pre[i], &p.frag[i], &p.output], false, vk::PipelineCache::null()).expect("a fast link"))
        .collect()
}

/// Parts, links on them, then each gone in the safe order.
fn graphics(r: &Rig, route: &str, vs: &[u8], ps: &[u8], cache: vk::PipelineCache) {
    let base = reading();
    let t = Instant::now();
    let made = parts(r, vs, ps, cache);
    let with_parts = row(route, "parts live", base, 2 * r.n, ms(t));
    let t = Instant::now();
    let linked = links(r, &made);
    let with_links = row(route, "+ fast links", with_parts, r.n, ms(t));
    drop(linked);
    row(route, "links destroyed", with_links, r.n, 0.0);
    drop(made);
    row(route, "all destroyed (against the start)", base, 2 * r.n, 0.0);
}

#[test]
fn g32_compute_plain() {
    let Some(r) = rig(false) else { return };
    let Some(cs) = spirv(CS) else { return };
    let route = if r.dev.extensions.extras.shader_stats { "compute compiled, statistics flag" } else { "compute compiled" };
    let base = reading();
    let t = Instant::now();
    let live = computes(&r, &cs, vk::PipelineCache::null());
    row(route, "live", base, r.n, ms(t));
    drop(live);
    row(route, "destroyed", base, r.n, 0.0);
}

#[test]
fn g32_compute_store() {
    let Some(r) = rig(true) else { return };
    let Some(cs) = spirv(CS) else { return };
    let null = vk::PipelineCache::null();
    let base = reading();
    let t = Instant::now();
    let first = computes(&r, &cs, null);
    row("compute compiled with capture, then released", "live", base, r.n, ms(t));
    drop(first);
    store_bytes(&r, "compute from binary", r.n);
    assert_eq!(count("published"), r.n as u64, "the driver gave two modules one key: unique() does not reach it, no route here is valid");
    let base = row("compute compiled with capture, then released", "destroyed", base, r.n, 0.0);
    let t = Instant::now();
    let live = computes(&r, &cs, null);
    row("compute from binary", "live", base, r.n, ms(t));
    assert_eq!(count("hits"), r.n as u64, "every create came from the store");
    drop(live);
    row("compute from binary", "destroyed", base, r.n, 0.0);
}

/// A cache filled once and read back, as a run gets it from its file, then destroyed under the live pipelines.
#[test]
fn g32_compute_cache() {
    let Some(r) = rig(false) else { return };
    let Some(cs) = spirv(CS) else { return };
    let raw = r.dev.device().clone();
    let data = filled(&r, |cache| drop(computes(&r, &cs, cache)));
    let base = reading();
    let info = vk::PipelineCacheCreateInfo::default().initial_data(&data);
    // SAFETY: the data came from this driver a moment ago.
    let cache = unsafe { raw.create_pipeline_cache(&info, None) }.expect("a cache");
    let loaded = row("compute from cache", &format!("cache of {} KiB opened", data.len() >> 10), base, r.n, 0.0);
    let (mut live, mut missed) = (Vec::new(), 0);
    let t = Instant::now();
    for i in 0..r.n {
        let module = r.dev.shader_module(&unique(&cs, i as u32)).expect("module");
        match Pipeline::compute_cached(&r.dev, &r.layout, &module, cache).expect("a cache-only create") {
            Probe::Hit(p) => live.push(p),
            Probe::Miss | Probe::Unsupported => missed += 1,
        }
    }
    let with = row("compute from cache", &format!("live, {missed} not in the cache"), loaded, r.n, ms(t));
    // SAFETY: no create uses the cache now; pipelines do not refer to it.
    unsafe { raw.destroy_pipeline_cache(cache, None) };
    row("compute from cache", "cache destroyed, pipelines live", with, r.n, 0.0);
    drop(live);
    row("compute from cache", "all destroyed (against the start)", base, r.n, 0.0);
}

/// The data of a new cache after `fill` made its pipelines with it.
fn filled(r: &Rig, fill: impl FnOnce(vk::PipelineCache)) -> Vec<u8> {
    let raw = r.dev.device();
    // SAFETY: a new cache of this device, destroyed here after its last use.
    unsafe {
        let cache = raw.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None).expect("a cache");
        fill(cache);
        let data = raw.get_pipeline_cache_data(cache).expect("cache data");
        raw.destroy_pipeline_cache(cache, None);
        data
    }
}

#[test]
fn g32_parts_plain() {
    let Some(r) = rig(false) else { return };
    let (Some(vs), Some(ps)) = (spirv(VS), spirv(PS)) else { return };
    graphics(&r, "parts compiled", &vs, &ps, vk::PipelineCache::null());
}

#[test]
fn g32_parts_store() {
    let Some(r) = rig(true) else { return };
    let (Some(vs), Some(ps)) = (spirv(VS), spirv(PS)) else { return };
    let null = vk::PipelineCache::null();
    drop(parts(&r, &vs, &ps, null));
    store_bytes(&r, "parts from binary", 2 * r.n);
    assert_eq!(count("published"), 2 * r.n as u64, "each part is a store entry of its own");
    graphics(&r, "parts from binary", &vs, &ps, null);
    assert_eq!(count("hits"), 2 * r.n as u64, "every part came from the store");
}

#[test]
fn g32_parts_cache() {
    let Some(r) = rig(false) else { return };
    let (Some(vs), Some(ps)) = (spirv(VS), spirv(PS)) else { return };
    let raw = r.dev.device().clone();
    let data = filled(&r, |cache| drop(parts(&r, &vs, &ps, cache)));
    let info = vk::PipelineCacheCreateInfo::default().initial_data(&data);
    // SAFETY: the data came from this driver a moment ago; destroyed below, after the last create.
    let cache = unsafe { raw.create_pipeline_cache(&info, None) }.expect("a cache");
    graphics(&r, "parts from cache", &vs, &ps, cache);
    say("G32", "ROUTE", &format!("parts from cache | last part a cache hit: {}", {
        let module = r.dev.shader_module(&unique(&ps, 0)).expect("module");
        let stage = Stage { stage: vk::ShaderStageFlags::FRAGMENT, module: &module };
        drop(lib::fragment_shader(&r.dev, &r.layout, &stage, cache).expect("fragment part"));
        lib::last_was_cached()
    }));
    // SAFETY: as above.
    unsafe { raw.destroy_pipeline_cache(cache, None) };
}

/// The crash class of `VICTORY_GPL_PART_KEEP` (w122, w241): the faults came in creates after parts were destroyed under
/// live links, so more parts and links follow the destroy.
#[test]
fn g32_parts_destroyed_under_links() {
    if std::env::var("VICTORY_G32_DESTROY_PARTS").as_deref() != Ok("1") {
        return say("G32", "SKIP", "crash class: VICTORY_G32_DESTROY_PARTS=1, after the other routes");
    }
    let Some(r) = rig(true) else { return };
    let (Some(vs), Some(ps)) = (spirv(VS), spirv(PS)) else { return };
    let null = vk::PipelineCache::null();
    drop(parts(&r, &vs, &ps, null));
    let base = reading();
    let mut made = parts(&r, &vs, &ps, null);
    let kept = links(&r, &made);
    let route = "links from binary parts";
    let before = row(route, "parts and links live", base, r.n, 0.0);
    made.pre.clear();
    made.frag.clear();
    let after = row(route, "parts destroyed, links live", before, r.n, 0.0);
    let again = parts(&r, &vs, &ps, null);
    let more = links(&r, &again);
    row(route, "the same parts and links made again", after, r.n, 0.0);
    drop((more, again, kept));
    row(route, "all destroyed (against the start)", base, r.n, 0.0);
}

// ---- who allocates the dictionary, and can its copies share pages ----

static BIG_CALLS: AtomicU64 = AtomicU64::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);

unsafe extern "system" fn on_alloc(_: *mut c_void, size: usize, align: usize, _: vk::SystemAllocationScope) -> *mut c_void {
    let mut p = std::ptr::null_mut();
    // SAFETY: Vulkan asks for a power of two; 16 is one `posix_memalign` takes.
    if size == 0 || unsafe { libc::posix_memalign(&raw mut p, align.max(16), size) } != 0 {
        return std::ptr::null_mut();
    }
    CALLS.fetch_add(1, Relaxed);
    if size >= DICT {
        BIG_CALLS.fetch_add(1, Relaxed);
    }
    p
}

unsafe extern "system" fn on_realloc(user: *mut c_void, old: *mut c_void, size: usize, align: usize, scope: vk::SystemAllocationScope) -> *mut c_void {
    // SAFETY: `old` is null or a live block of `on_alloc`; the copy stays inside both blocks.
    unsafe {
        if size == 0 {
            libc::free(old);
            return std::ptr::null_mut();
        }
        let new = on_alloc(user, size, align, scope);
        if !old.is_null() && !new.is_null() {
            std::ptr::copy_nonoverlapping(old.cast::<u8>(), new.cast::<u8>(), size.min(libc::malloc_usable_size(old)));
            libc::free(old);
        }
        new
    }
}

unsafe extern "system" fn on_free(_: *mut c_void, p: *mut c_void) {
    // SAFETY: null or a live block of `on_alloc`.
    unsafe { libc::free(p) };
}

/// One compute create through `shared` with `callbacks` as its allocator.
fn with_callbacks(r: &Rig, shared: &Shared, m: &ShaderModule, callbacks: &vk::AllocationCallbacks) -> (vk::Pipeline, Outcome) {
    let stage = Stage { stage: vk::ShaderStageFlags::COMPUTE, module: m };
    let mut inline = m.inline_code().map(|code| vk::ShaderModuleCreateInfo::default().code(code));
    let mut stage_info = stage.info();
    if let Some(ref mut smci) = inline {
        stage_info.p_next = std::ptr::from_mut(smci).cast::<c_void>();
    }
    let info = vk::ComputePipelineCreateInfo::default().flags(r.layout.pipeline_create_flags()).stage(stage_info).layout(r.layout.handle());
    let keyed = vk::PipelineCreateInfoKHR {
        p_next: std::ptr::from_ref(&info).cast::<c_void>().cast_mut(),
        ..Default::default()
    };
    let mut chained = info;
    let raw = r.dev.device().clone();
    let mut make = |p_next: *const c_void, _: bool| {
        chained.p_next = p_next;
        // SAFETY: the stage borrows a live module, the layout is this device's, the callbacks are plain functions.
        unsafe { raw.create_compute_pipelines(vk::PipelineCache::null(), &[chained], Some(callbacks)) }
            .map_err(|(_, e)| format!("vkCreateComputePipelines: {e}"))
    };
    let (made, outcome) = pipeline_binary::create_in(&r.dev, shared, &keyed, info.flags, std::ptr::null(), &mut make).expect("a pipeline");
    (made[0], outcome)
}

#[test]
fn g32_dictionary_pages() {
    let Some(r) = rig(false) else { return };
    let Some(cs) = spirv(CS) else { return };
    if !r.dev.extensions.pipeline_binary {
        return say("G32", "SKIP", "no VK_KHR_pipeline_binary");
    }
    let shared = Shared::open(&r.dev, &r.dir.path().join("own")).expect("the store opens");
    let callbacks = vk::AllocationCallbacks {
        pfn_allocation: Some(on_alloc),
        pfn_reallocation: Some(on_realloc),
        pfn_free: Some(on_free),
        ..Default::default()
    };
    // SAFETY: each pipeline was made with these callbacks and no command names it.
    let destroy = |p: vk::Pipeline| unsafe { r.dev.device().destroy_pipeline(p, Some(&callbacks)) };
    let modules: Vec<ShaderModule> = (0..r.n as u32).map(|i| r.dev.shader_module(&unique(&cs, i)).expect("module")).collect();
    for m in &modules {
        destroy(with_callbacks(&r, &shared, m, &callbacks).0);
    }
    CALLS.store(0, Relaxed);
    BIG_CALLS.store(0, Relaxed);
    let route = "compute from binary, own allocator";
    let base = reading();
    let t = Instant::now();
    let live: Vec<_> = modules.iter().map(|m| with_callbacks(&r, &shared, m, &callbacks)).collect();
    assert!(live.iter().all(|(_, o)| *o == Outcome::Hit), "every create came from the store");
    let before = row(route, "live", base, r.n, ms(t));
    let text = format!("{route} | the driver asked our allocator {} times, {} of them for >= 2 MiB", CALLS.load(Relaxed), BIG_CALLS.load(Relaxed));
    say("G32", "ROUTE", &text);
    let copies = dictionaries().expect("own memory is readable");
    let t = Instant::now();
    // SAFETY: the pipelines are alive, so nothing frees their blocks; the driver has no work for them now and a
    // dictionary is only read.
    let bytes = unsafe { share_pages(&copies, DICT) }.expect("the copies share pages");
    row(route, &format!("{} copies put on shared pages, {} MiB", copies.len(), bytes >> 20), before, r.n, ms(t));
    // The driver goes on: one more create from a binary, then every destroy.
    let (extra, outcome) = with_callbacks(&r, &shared, &modules[0], &callbacks);
    assert_eq!(outcome, Outcome::Hit);
    destroy(extra);
    live.into_iter().for_each(|(p, _)| destroy(p));
    row(route, "all destroyed (against the start)", base, r.n, 0.0);
}
