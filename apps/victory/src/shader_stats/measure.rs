//! The device half of `victory shader-stats`: builds the pipelines the
//! runtime would and reads what the driver compiled
//! (`VK_KHR_pipeline_executable_properties`).
//!
//! Compute goes through [`Session`], which makes the pipeline the way the
//! run's `compute::make` does (same layout, same create flags and robustness,
//! from `Pipeline::compute`) with the pipeline cache off, so the driver
//! compiles it and reports statistics. Graphics, and compute when the two are
//! mixed, go through [`via_runtime`]: the runtime's own warm-build path
//! (`hot_pipelines::build`, whole pipelines, `VICTORY_GPL=0`), which already
//! knows each pipeline's formats and state from the run's `hot-pipelines.txt`.
//!
//! Process-wide switches the device reads are set once, before it exists
//! ([`prepare`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;
use victory_gpu::pipeline::hot_pipelines::{self, Entry};
use victory_vulkan::device::{self, Device};
use victory_vulkan::pipeline::{Layout, Pipeline};
use victory_vulkan::shader_stats::{self, ExecutableStats};

use super::report::Outcome;
use super::select::Target;

/// What the process must ask of the driver, decided by the flags.
pub struct Options {
    /// `--cold`: NVIDIA's own shader disk cache off, so every pipeline compiles.
    pub cold: bool,
    /// `--dump`: capture internal representations (and where `log` writes them on the runtime path).
    pub dump: Option<PathBuf>,
    /// The runtime path: whole pipelines and a private pipeline cache.
    pub runtime: bool,
}

fn set(name: &str, value: impl AsRef<std::ffi::OsStr>) {
    // SAFETY: called from `prepare` before the device or any thread of ours exists:
    // nothing else reads or writes the environment yet.
    unsafe { std::env::set_var(name, value) };
}

/// Sets the environment the device and the pipeline code read at creation.
/// Call once, first.
pub fn prepare(o: &Options) {
    // The driver's statistics, and no stored binaries (a binary imported from the store was not compiled now).
    set("VICTORY_SHADER_STATS", "1");
    // `scripts/sass` asks for the binaries the driver made, in a private store (`VICTORY_PIPELINE_BINARY_DIR`).
    set("VICTORY_PIPELINE_STORE", if std::env::var_os("VICTORY_SASS_STORE").is_some() { "binary" } else { "cache" });
    if o.cold {
        set("__GL_SHADER_DISK_CACHE", "0");
    }
    if let Some(dir) = &o.dump {
        set("VICTORY_SASS_DUMP", dir);
    }
    if o.runtime {
        set("VICTORY_GPL", "0");
        set("VICTORY_WARM_FORCE", "1");
        let private = std::env::temp_dir().join(format!("shader-stats-cache-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&private);
        set("VICTORY_PIPELINE_CACHE_DIR", private);
    }
}

/// A device and the layout every title pipeline shares.
pub struct Session {
    // The layout is dropped before the device it was made on.
    layout: Layout,
    dev: Device,
}

impl Session {
    /// `Ok(None)`: no Vulkan device on this machine (the answer, not an error).
    pub fn open() -> Result<Option<Session>, String> {
        let Some(dev) = device::create(c"shader_stats", &[])? else { return Ok(None) };
        if !dev.extensions.extras.shader_stats {
            return Err("this driver has no VK_KHR_pipelineExecutableInfo (pipelineExecutableInfo feature)".into());
        }
        let layout = Layout::new(&dev)?;
        Ok(Some(Session { layout, dev }))
    }

    pub fn device_name(&self) -> String {
        format!("vendor {:#06x}", self.dev.vendor_id())
    }

    /// Compiles one compute module and reads its statistics. `ms` is the driver's compile time.
    pub fn compute(&self, spirv: &[u8], representations: bool) -> Result<(Outcome, f64), String> {
        let dev = &self.dev;
        // A heap-form module (`VICTORY_DESC_HEAP=1`) can only run as a heap pipeline, as in `compute::make`.
        let heap_form = device_heap_asked() && victory_spirv_emit::emitter::heap_image::module_uses_descriptor_heap(spirv);
        if !victory_spirv_emit::emitter::heap_image::device_can_run_heap_form(dev.extensions.descriptor_heap, heap_form) {
            return Err("heap-form module, but this device lacks VK_EXT_descriptor_heap".into());
        }
        let module = dev.shader_module(spirv)?;
        let began = Instant::now();
        let pipeline = if heap_form {
            let words: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            if victory_vulkan::desc_heap::pipeline::needs_legacy(&words) {
                return Err("uses the descriptor heap but declares a binding the heap mapping lacks".into());
            }
            Pipeline::compute_heap(dev, &module)?
        } else {
            Pipeline::compute_uncached(dev, &self.layout, &module)?
        };
        let ms = began.elapsed().as_secs_f64() * 1e3;
        let (execs, errors) = match shader_stats::collect(dev, pipeline.handle(), representations) {
            Ok(found) => found,
            Err(why) => return Ok((Outcome::Measured(Vec::new(), vec![why]), ms)),
        };
        Ok((Outcome::Measured(execs, errors), ms))
    }
}

fn device_heap_asked() -> bool {
    victory_vulkan::desc_heap::asked()
}

/// Shader containers of `wanted` hashes in `rpf`, by hash.
fn containers(rpf: &Path, wanted: &std::collections::HashSet<String>) -> Result<HashMap<String, Vec<u8>>, String> {
    use rayon::prelude::*;
    let data = std::fs::read(rpf).map_err(|e| format!("{}: {e}", rpf.display()))?;
    let found: HashMap<String, Vec<u8>> = victory_shaders::sources::sources(&data)
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            let hash = victory_core::hash::hash(&bytes).to_hex();
            let hash = &hash[..16];
            wanted.contains(hash).then(|| (hash.to_owned(), bytes.to_vec()))
        })
        .collect();
    Ok(found)
}

/// The hashes of a pipeline label (`mesh:h(n)+pixel:h(n)`), sorted: a key that
/// does not depend on the order the runtime listed the stages in.
fn label_key(label: &str) -> Vec<String> {
    let mut hashes: Vec<String> = crate::sass_board::parse::components(label).into_iter().map(|c| c.hash).collect();
    hashes.sort();
    hashes
}

/// The runtime entry that builds `target`: its compute entry, or a graphics
/// entry of `entries` with the same stage hashes (any state variant, the
/// non-dual one first).
fn entry_for(target: &Target, entries: &[Entry]) -> Option<Entry> {
    let mut want: Vec<String> = target.parts.iter().map(|c| c.hash.clone()).collect();
    want.sort();
    if target.is_compute() {
        return Some(Entry::Compute { hash: want.remove(0) });
    }
    let mut same: Vec<&Entry> = entries
        .iter()
        .filter(|e| matches!(e, Entry::Graphics { .. }))
        .filter(|e| {
            let mut have: Vec<String> = e.hashes().into_iter().map(str::to_owned).collect();
            have.sort();
            have == want
        })
        .collect();
    same.sort_by_key(|e| matches!(e, Entry::Graphics { dual: true, .. }));
    same.first().map(|e| (*e).clone())
}

/// Builds `targets` with the runtime's warm path and returns each one's
/// outcome by key. `entries` come from the run's `hot-pipelines.txt`.
pub fn via_runtime(targets: &[&Target], entries: &[Entry], rpf: &Path) -> Result<HashMap<String, Outcome>, String> {
    type SunkExecs = Vec<(String, Vec<ExecutableStats>)>;
    let sunk: Arc<Mutex<SunkExecs>> = Arc::default();
    let sink = Arc::clone(&sunk);
    shader_stats::set_sink(move |label, execs| sink.lock().push((label.to_owned(), execs.to_vec())));
    let mut asked: Vec<(&Target, Entry)> = Vec::new();
    let mut out: HashMap<String, Outcome> = HashMap::new();
    for t in targets {
        match entry_for(t, entries) {
            Some(e) => asked.push((t, e)),
            None => {
                out.insert(t.key.clone(), Outcome::Failed("no graphics entry with these shaders in hot-pipelines.txt".into()));
            }
        }
    }
    let wanted: std::collections::HashSet<String> = asked.iter().flat_map(|(_, e)| e.hashes().into_iter().map(str::to_owned)).collect();
    let found = containers(rpf, &wanted)?;
    let list: Vec<Entry> = asked.iter().map(|(_, e)| e.clone()).collect();
    let report = hot_pipelines::build(&list, &found, 1);
    eprintln!("{}", report.line());
    let done = sunk.lock();
    for (t, _) in asked {
        let mut key: Vec<String> = t.parts.iter().map(|c| c.hash.clone()).collect();
        key.sort();
        let outcome = match done.iter().find(|(label, _)| label_key(label) == key) {
            Some((_, execs)) => Outcome::Measured(execs.clone(), Vec::new()),
            None => Outcome::Failed("the runtime path made no pipeline (refused, not translated, or its compile failed: read the log above)".into()),
        };
        out.insert(t.key.clone(), outcome);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sass_board::parse::Comp;

    fn t(parts: &[(&str, &str)]) -> Target {
        let parts: Vec<Comp> = parts.iter().map(|(k, h)| Comp { kind: (*k).into(), hash: (*h).into(), name: String::new() }).collect();
        Target { key: parts.iter().map(|c| c.hash.clone()).collect::<Vec<_>>().join("+"), label: String::new(), parts, ms_frame: None }
    }

    #[test]
    fn labels_key_by_sorted_hashes() {
        assert_eq!(label_key("pixel:bbbbbbbbbbbbbbbb(PS_B)+mesh:aaaaaaaaaaaaaaaa(MS_A)"), ["aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb"]);
        assert_eq!(label_key("compute:cccccccccccccccc"), ["cccccccccccccccc"]);
    }

    #[test]
    fn picks_the_graphics_entry_of_the_same_shaders_not_the_dual_one() {
        let text = "hot-pipeline|g|124|-|4|-|pixel:bbbbbbbbbbbbbbbb,mesh:aaaaaaaaaaaaaaaa|dual\n\
                    hot-pipeline|g|124|-|4|-|pixel:bbbbbbbbbbbbbbbb,mesh:aaaaaaaaaaaaaaaa\n\
                    hot-pipeline|g|124|-|4|-|pixel:cccccccccccccccc,mesh:aaaaaaaaaaaaaaaa\n\
                    hot-pipeline|c|dddddddddddddddd\n";
        let entries = hot_pipelines::parse_text(text);
        assert_eq!(entries.len(), 4, "{entries:?}");
        let e = entry_for(&t(&[("mesh", "aaaaaaaaaaaaaaaa"), ("pixel", "bbbbbbbbbbbbbbbb")]), &entries).unwrap();
        assert!(matches!(e, Entry::Graphics { dual: false, .. }));
        assert!(entry_for(&t(&[("mesh", "aaaaaaaaaaaaaaaa"), ("pixel", "eeeeeeeeeeeeeeee")]), &entries).is_none());
        assert!(matches!(entry_for(&t(&[("compute", "dddddddddddddddd")]), &entries), Some(Entry::Compute { .. })));
    }

    /// The trivial module `main() {}` with a 1x1x1 group: enough for a compile.
    fn empty_compute() -> Vec<u8> {
        let w: Vec<u32> = vec![
            0x0723_0203, 0x0001_0300, 0, 6, 0, // header, bound 6
            (2 << 16) | 17, 1, // OpCapability Shader
            (3 << 16) | 14, 0, 0, // OpMemoryModel Logical Simple
            (5 << 16) | 15, 5, 4, 0x6e69_616d, 0, // OpEntryPoint GLCompute %4 "main"
            (6 << 16) | 16, 4, 17, 1, 1, 1, // OpExecutionMode %4 LocalSize 1 1 1
            (2 << 16) | 19, 2, // %2 = OpTypeVoid
            (3 << 16) | 33, 3, 2, // %3 = OpTypeFunction %2
            (5 << 16) | 54, 2, 4, 0, 3, // %4 = OpFunction %2 None %3
            (2 << 16) | 248, 5, // %5 = OpLabel
            1 << 16 | 253, // OpReturn
            1 << 16 | 56, // OpFunctionEnd
        ];
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// Opens a real device and compiles one module: run through `scripts/gpu`
    /// (`cargo nextest run -p victory shader_stats --run-ignored only`).
    #[test]
    #[ignore = "needs a Vulkan device: run it through scripts/gpu"]
    fn a_trivial_compute_module_reports_statistics() {
        prepare(&Options { cold: true, dump: None, runtime: false });
        let Some(session) = Session::open().expect("device") else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let (outcome, _) = session.compute(&empty_compute(), false).expect("pipeline");
        let Outcome::Measured(execs, _) = outcome else { panic!("not measured") };
        assert!(!execs.is_empty(), "the driver listed no executable");
        assert!(execs[0].counters.regs.is_some() || execs[0].counters.vgprs.is_some(), "{:?}", execs[0].stats);
    }
}
