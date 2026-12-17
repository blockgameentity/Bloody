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
    let mut pipeline_create = vk::PipelineCreateInfoKHR::default();
    pipeline_create.p_next = std::ptr::from_ref(&info).cast::<c_void>().cast_mut();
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
