//! Driver statistics for individual compute modules from VICTORY_SPIRV_DUMP.
//! Run with VICTORY_SHADER_STATS=1 through scripts/gpu. No title or dispatch.
//! VICTORY_WG_FOLD controls the comparison width, as in the live recorder.

use ash::vk;
use victory_vulkan::{device, pipeline::{Layout, Pipeline}, shader_stats, wg_fold};

fn main() -> Result<(), String> {
    tracing_subscriber::fmt().with_ansi(false).init();
    let paths: Vec<_> = std::env::args_os().skip(1).collect();
    if paths.is_empty() {
        return Err("supply one or more compute .spv files".into());
    }
    let dev = device::create(c"compute_stats", &[])?.ok_or("no Vulkan adapter")?;
    if !dev.extensions.extras.shader_stats {
        return Err("requires VICTORY_SHADER_STATS=1 and pipelineExecutableInfo".into());
    }
    let layout = Layout::new(&dev)?;
    let measure = |label: &str, bytes: &[u8]| -> Result<(), String> {
        let module = dev.shader_module(bytes)?;
        let p = Pipeline::compute(&dev, &layout, &module, vk::PipelineCache::null())?;
        shader_stats::log(&dev, p.handle(), label);
        Ok(())
    };
    for path in paths {
        let path = std::path::Path::new(&path);
        let label = path.file_stem().unwrap_or_default().to_string_lossy();
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if wg_fold::local_size(&bytes).is_none() {
            return Err(format!("{label} has no compute local size"));
        }
        measure(&label, &bytes)?;
        if let Some(threads) = wg_fold::target() {
            match wg_fold::fold(&bytes, threads) {
                Ok(f) => {
                    measure(&format!("{label}-fold{}", f.k), &f.spirv)?;
                    let ind = wg_fold::fold_indirect(&bytes, threads)?;
                    measure(&format!("{label}-indirect{}", ind.k), &ind.spirv)?;
                    if let Some(dir) = std::env::var_os("VICTORY_FOLD_DUMP_DIR") {
                        let out = std::path::Path::new(&dir).join(format!("{label}-indirect.spv"));
                        std::fs::write(out, ind.spirv).map_err(|e| e.to_string())?;
                    }
                }
                Err(reason) => println!("{label} left unfolded ({reason:?})"),
            }
        }
    }
    Ok(())
}
