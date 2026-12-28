//! The store on the real driver, when there is one with `VK_KHR_pipeline_binary`:
//! a compute pipeline is compiled and captured once, then made from its binary.

use super::*;
use crate::device::ShaderModule;
use crate::pipeline::{Layout, Stage};

fn device() -> Option<Device> {
    match crate::device::create(c"pipeline_binary_tests", &[]) {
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
        "#version 450\nlayout(local_size_x = 64) in;\nshared uint s[64];\n\
         void main() {{ s[gl_LocalInvocationIndex] = gl_LocalInvocationIndex * {salt}u; barrier(); }}\n"
    );
    let words = crate::gates::glsl(&source, "comp")?;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    Some(device.shader_module(&bytes).expect("a valid compute module"))
}

/// One compute create through `shared`, as `pipeline_compute` does it.
fn make(device: &Device, shared: &Shared, layout: &Layout, m: &ShaderModule) -> (vk::Pipeline, Outcome) {
    let stage = Stage { stage: vk::ShaderStageFlags::COMPUTE, module: m };
    let mut inline = m.inline_code().map(|code| vk::ShaderModuleCreateInfo::default().code(code));
    let mut stage_info = stage.info();
    if let Some(ref mut smci) = inline {
        stage_info.p_next = std::ptr::from_mut(smci).cast::<c_void>();
    }
    let info = vk::ComputePipelineCreateInfo::default()
        .flags(layout.pipeline_create_flags())
        .stage(stage_info)
        .layout(layout.handle());
    let pipeline_create = vk::PipelineCreateInfoKHR {
        p_next: std::ptr::from_ref(&info).cast::<c_void>().cast_mut(),
        ..Default::default()
    };
    let mut chained = info;
    let raw = device.device().clone();
    let mut make = |p_next: *const c_void, cached: bool| {
        assert!(!cached || p_next.is_null(), "a binary or capture chain never gets a cache");
        chained.p_next = p_next;
        // SAFETY: the stage borrows a live module and the layout is this device's.
        unsafe { raw.create_compute_pipelines(vk::PipelineCache::null(), &[chained], None) }
            .map_err(|(_, e)| format!("vkCreateComputePipelines: {e}"))
    };
    if std::env::var_os("VICTORY_TEST_PRINT_KEY").is_some() {
        // Run twice and compare: the store needs the key to be the same in every process.
        let key = import::pipeline_key(device, &shared.api, &pipeline_create).expect("a key");
        eprintln!("pipeline key {}", key.iter().map(|b| format!("{b:02x}")).collect::<String>());
    }
    let (pipelines, outcome) =
        create_in(device, shared, &pipeline_create, info.flags, std::ptr::null(), &mut make).expect("a pipeline");
    (pipelines[0], outcome)
}

#[test]
fn a_fixed_module_has_a_key() {
    let Some(device) = device() else { return };
    if !device.extensions.pipeline_binary {
        return;
    }
    let layout = Layout::new(&device).expect("the default layout");
    let Some(m) = module(&device, 12345) else { return };
    let dir = tempfile::tempdir().expect("a temporary directory");
    let shared = Shared::open(&device, &dir.path().join("binaries")).expect("the store opens");
    let (p, _) = make(&device, &shared, &layout, &m);
    // SAFETY: made just above, used by nothing.
    unsafe { device.device().destroy_pipeline(p, None) };
}

#[test]
fn a_compute_pipeline_is_captured_once_then_made_from_its_binary() {
    let Some(device) = device() else { return };
    if !device.extensions.pipeline_binary {
        eprintln!("no VK_KHR_pipeline_binary on this device; skipping");
        return;
    }
    let layout = Layout::new(&device).expect("the default layout");
    let salt = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(7, |d| d.subsec_nanos())
        | 1;
    let Some(m) = module(&device, salt) else {
        eprintln!("no glslangValidator; skipping");
        return;
    };
    let dir = tempfile::tempdir().expect("a temporary directory");
    let root = dir.path().join("binaries");
    let shared = Shared::open(&device, &root).expect("the store opens");
    assert!(root.join(victory_pipeline::ID_FILE).is_file(), "store.id names the driver");

    let destroy = |p: vk::Pipeline| unsafe { device.device().destroy_pipeline(p, None) };
    let (first, outcome) = make(&device, &shared, &layout, &m);
    destroy(first);
    assert_eq!(outcome, Outcome::Published, "a miss is compiled, captured and stored");
    assert_eq!(shared.stats.published.load(Relaxed), 1);
    let (files, bytes) = shared.store.size(&shared.driver);
    assert_eq!(files, 1);
    eprintln!("one compute binary: {bytes} bytes on disk");

    let (second, outcome) = make(&device, &shared, &layout, &m);
    destroy(second);
    assert_eq!(outcome, Outcome::Hit, "made from the stored binary");
    assert_eq!(shared.stats.hits.load(Relaxed), 1);
    // The same store with `VICTORY_BINARY_SHARE`: two imports, both hits, and whatever large binary
    // the driver's entry carries is made once.
    let sharing = Shared::open(&device, &root).expect("reopened").sharing(true);
    for _ in 0..2 {
        let (p, outcome) = make(&device, &sharing, &layout, &m);
        destroy(p);
        assert_eq!(outcome, Outcome::Hit, "made from the stored binary, shared or not");
    }
    let (held, reused, _) = sharing.shelf.as_ref().map_or((0, 0, 0), share::Shelf::counts);
    eprintln!("shared: {held} binaries held, {reused} reused");
    assert_eq!(reused, held, "the second create takes every kept object");

    // The same module in a second process's store: one store, one key.
    let again = Shared::open(&device, &root).expect("reopened");
    assert_eq!(again.driver, shared.driver, "the identity is stable");
    let (third, outcome) = make(&device, &again, &layout, &m);
    destroy(third);
    assert_eq!(outcome, Outcome::Hit);

    // A corrupted file is dropped before the driver sees it, and recaptured.
    let file = walk(&root.join(shared.driver.to_hex()));
    let mut bytes = std::fs::read(&file).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xff;
    std::fs::write(&file, bytes).unwrap();
    let (fourth, outcome) = make(&device, &again, &layout, &m);
    destroy(fourth);
    assert_eq!(outcome, Outcome::Published);
    assert_eq!(again.stats.corrupt.load(Relaxed), 1);
}

/// The one `.bin` file under `dir`.
fn walk(dir: &Path) -> PathBuf {
    for sub in std::fs::read_dir(dir).unwrap().flatten() {
        if !sub.file_type().unwrap().is_dir() {
            continue;
        }
        for f in std::fs::read_dir(sub.path()).unwrap().flatten() {
            if f.path().extension().is_some_and(|e| e == "bin") {
                return f.path();
            }
        }
    }
    panic!("no entry under {}", dir.display());
}

// ---- G18: driver host memory per live pipeline ------------------------------------------------

/// Live malloc bytes (`hblkhd + uordblks`: the driver's own `malloc`, since the tests have no
/// custom allocator) and `RssAnon` in bytes.
fn host_bytes() -> (u64, u64) {
    // SAFETY: a plain query of the process's malloc state.
    let m = unsafe { libc::mallinfo2() };
    let anon_kb = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find_map(|l| l.strip_prefix("RssAnon:").map(str::to_owned)))
        .and_then(|l| l.split_whitespace().next().and_then(|n| n.parse::<u64>().ok()))
        .unwrap_or(0);
    ((m.hblkhd + m.uordblks) as u64, anon_kb * 1024)
}

fn per(n: usize, after: (u64, u64), before: (u64, u64)) -> String {
    let d = |a: u64, b: u64| (a as i64 - b as i64) / n.max(1) as i64;
    format!("malloc {:+} B/pipe, anon {:+} B/pipe", d(after.0, before.0), d(after.1, before.1))
}

/// A compute module with `ops` dependent arithmetic steps whose result is stored to set 0
/// binding 0, so the compiler cannot drop it (a bigger program has a bigger binary).
fn big_module(device: &Device, salt: u32, ops: u32) -> Option<ShaderModule> {
    let mut body = String::new();
    for k in 0..ops {
        body += &format!("a = a * {}.0 + sin(a + {}.5); ", (k % 7) + 2, (k ^ salt) % 13);
    }
    let source = format!(
        "#version 450\nlayout(local_size_x = 64) in;\nlayout(std430, set = 0, binding = 0) buffer P {{ float d[]; }};\n\
         void main() {{ float a = float(gl_GlobalInvocationID.x + {salt}u); {body} d[gl_GlobalInvocationID.x] = a; }}\n"
    );
    let words = crate::gates::glsl(&source, "comp")?;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    device.shader_module(&bytes).ok()
}

/// One compute pipeline, compiled plainly (no cache, no store).
fn make_plain(device: &Device, layout: &Layout, m: &ShaderModule) -> vk::Pipeline {
    let stage = Stage { stage: vk::ShaderStageFlags::COMPUTE, module: m };
    let mut inline = m.inline_code().map(|code| vk::ShaderModuleCreateInfo::default().code(code));
    let mut stage_info = stage.info();
    if let Some(ref mut smci) = inline {
        stage_info.p_next = std::ptr::from_mut(smci).cast::<c_void>();
    }
    let info = vk::ComputePipelineCreateInfo::default()
        .flags(layout.pipeline_create_flags())
        .stage(stage_info)
        .layout(layout.handle());
    // SAFETY: the stage borrows a live module and the layout is this device's.
    unsafe { device.device().create_compute_pipelines(vk::PipelineCache::null(), &[info], None) }
        .map_err(|(_, e)| e)
        .expect("a plain compute pipeline")[0]
}

/// `VICTORY_GATES=G18`: what the driver keeps in host memory for a live pipeline, by how it was
/// made, and what a destroy gives back. Prints `GATE G18 ...` lines (read with `--no-capture`).
/// w116 (binary store) measured ~1.13 bytes of driver malloc per byte of imported binary; this
/// says whether an import costs more than a compile, and whether the GPL parts of a fast link
/// can go once the link exists.
#[test]
fn g18_host_memory_per_pipeline() {
    if !crate::gates::opted_in("G18") {
        return;
    }
    let Some(device) = device() else { return };
    let layout = Layout::new(&device).expect("the default layout");
    let ops: u32 = std::env::var("VICTORY_G18_OPS").ok().and_then(|v| v.parse().ok()).unwrap_or(600);
    let n: usize = std::env::var("VICTORY_G18_N").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
    let salt0 = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(7, |d| d.subsec_nanos() & 0xffff);
    let modules: Vec<ShaderModule> = (0..n as u32).filter_map(|i| big_module(&device, salt0 + i * 3 + 1, ops)).collect();
    if modules.len() != n {
        eprintln!("GATE G18 SKIP no glslangValidator");
        return;
    }
    let destroy = |p: vk::Pipeline| unsafe { device.device().destroy_pipeline(p, None) };

    // 1. Compiled plainly.
    let before = host_bytes();
    let plain: Vec<vk::Pipeline> = modules.iter().map(|m| make_plain(&device, &layout, m)).collect();
    let live = host_bytes();
    plain.into_iter().for_each(destroy);
    let freed = host_bytes();
    eprintln!("GATE G18 compute plain compile ({ops} ops): live {} | after destroy {}", per(n, live, before), per(n, freed, before));

    // 2. Through the store: the first create compiles with capture, the second imports.
    if device.extensions.pipeline_binary {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let shared = Shared::open(&device, &dir.path().join("binaries")).expect("the store opens");
        let before = host_bytes();
        let captured: Vec<vk::Pipeline> = modules.iter().map(|m| make(&device, &shared, &layout, m).0).collect();
        let live = host_bytes();
        captured.into_iter().for_each(destroy);
        let freed = host_bytes();
        let (files, bytes) = shared.store.size(&shared.driver);
        eprintln!(
            "GATE G18 compute compile+capture: live {} | after destroy {} | store {files} files, {} B/file",
            per(n, live, before),
            per(n, freed, before),
            bytes / files.max(1) as u64
        );
        // Without and with `VICTORY_BINARY_SHARE`: the difference per pipeline is what one object for
        // the large binary of every entry saves in driver memory.
        let mut shared = shared;
        for share in [false, true] {
            shared = shared.sharing(share);
            let before = host_bytes();
            let imported: Vec<(vk::Pipeline, Outcome)> = modules.iter().map(|m| make(&device, &shared, &layout, m)).collect();
            let hits = imported.iter().filter(|(_, o)| *o == Outcome::Hit).count();
            let live = host_bytes();
            imported.into_iter().for_each(|(p, _)| destroy(p));
            let freed = host_bytes();
            let (held, reused, _) = shared.shelf.as_ref().map_or((0, 0, 0), share::Shelf::counts);
            eprintln!(
                "GATE G18 compute import share={share} ({hits}/{n} hits, {held} held, {reused} reused): live {} | after destroy {}",
                per(n, live, before),
                per(n, freed, before)
            );
        }
    }

    // 3. GPL: parts alone, with their links, and the links once the parts are destroyed.
    if crate::pipeline_library::missing(&device).is_empty() {
        gpl_memory(&device, &layout, n, salt0);
    }
    eprintln!("GATE G18 PASS (numbers above are the result)");
}

fn gpl_memory(device: &Device, layout: &Layout, n: usize, salt0: u32) {
    use crate::pipeline_library as library;
    let make_module = |source: String, stage: &str| -> Option<ShaderModule> {
        let words = crate::gates::glsl(&source, stage)?;
        device.shader_module(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).ok()
    };
    let mut vs = Vec::new();
    let mut fs = Vec::new();
    for i in 0..n as u32 {
        let k = salt0 + i * 5 + 2;
        let v = make_module(format!("#version 450\nvoid main() {{ gl_Position = vec4(float(gl_VertexIndex & 1) * {k}.0, float(gl_VertexIndex >> 1) + {k}.5, 0.0, 1.0); }}\n"), "vert");
        let f = make_module(format!("#version 450\nlayout(location = 0) out vec4 c;\nvoid main() {{ c = vec4(gl_FragCoord.xy * {k}.0, {k}.5, 1.0); }}\n"), "frag");
        let (Some(v), Some(f)) = (v, f) else { return };
        vs.push(v);
        fs.push(f);
    }
    let null = vk::PipelineCache::null();
    let before = host_bytes();
    let vi = library::vertex_input(device, None, null).expect("vertex input");
    let out = library::fragment_output(device, &[vk::Format::R8G8B8A8_UNORM], None, null).expect("fragment output");
    let pre: Vec<_> = vs
        .iter()
        .map(|m| library::pre_raster(device, layout, &[Stage { stage: vk::ShaderStageFlags::VERTEX, module: m }], null).expect("pre-raster part"))
        .collect();
    let frag: Vec<_> = fs
        .iter()
        .map(|m| library::fragment_shader(device, layout, &Stage { stage: vk::ShaderStageFlags::FRAGMENT, module: m }, null).expect("fragment part"))
        .collect();
    let parts = host_bytes();
    let links: Vec<_> = (0..n)
        .map(|i| library::link(device, layout, &[&vi, &pre[i], &frag[i], &out], false, null).expect("a fast link"))
        .collect();
    let linked = host_bytes();
    drop(pre);
    drop(frag);
    let parts_gone = host_bytes();
    drop(links);
    let all_gone = host_bytes();
    eprintln!(
        "GATE G18 gpl ({n} pre-raster + {n} fragment parts, {n} fast links): parts {} | + links {} | links, parts destroyed {} | all destroyed {}",
        per(n, parts, before),
        per(n, linked, parts),
        per(n, parts_gone, linked),
        per(n, all_gone, before)
    );
}
