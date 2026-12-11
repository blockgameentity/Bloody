//! `victory precompile`'s pipeline-library step: every translated shader's
//! part, made into the pipeline cache a run reads.
//!
//! A pre-rasterization part depends on the vertex shader alone (and whether a
//! rectangle stage completes it), a fragment part on the pixel shader alone, so
//! they can be made from the translations without a recording of which
//! pipelines a title binds. A run then finds them in the cache
//! (`gpl_*_cached` in its report) instead of compiling them on the draw path.
//! A vertex shader whose integer attributes a run retypes is another module,
//! and is not made here.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;
use victory_vulkan::device::Device;
use victory_vulkan::pipeline_library::{self as library, Kind};

use super::parts;

/// What the step did.
#[derive(Debug, Default)]
pub struct Report {
    /// Translations in the cache, and how many of them were looked at.
    pub translations: usize,
    pub asked: usize,
    /// Parts made, by shader stage; of all of them, how many the cache already held.
    pub vertex: usize,
    pub rect: usize,
    pub pixel: usize,
    pub mesh: usize,
    pub compute: usize,
    pub cached: u64,
    /// Translations of another stage (geometry, tessellation), or unreadable.
    pub other: usize,
    /// Compute driver binaries published to `BinaryStore` (`VICTORY_PIPELINE_BINARIES=1`).
    pub binaries: usize,
    /// Compute driver binaries already present in `BinaryStore`.
    pub binaries_cached: usize,
    /// `(hash, why)` of every part the driver refused.
    pub refused: Vec<(String, String)>,
    pub seconds: f64,
    /// The cache file, and whether it was written.
    pub cache: Option<PathBuf>,
    pub written: bool,
}

/// Makes the parts of the first `limit` translations on `threads` threads, and
/// writes the cache.
pub fn libraries(device: &Device, threads: usize, limit: Option<usize>) -> Result<Report, String> {
    let missing = library::missing(device);
    if !missing.is_empty() {
        return Err(format!("this device has no {}", missing.join(", ")));
    }
    let layout = crate::pipeline::vulkan::layout_with_sets(device, &[])
        .ok_or("no pipeline layout on this device")?;
    let Some(cache) = crate::pipeline::vk_cache::cache(device) else {
        return Err("no pipeline cache to make the parts into (VICTORY_PIPELINE_CACHE=0?)".to_owned());
    };
    let began = std::time::Instant::now();
    let hashes = victory_shaders::fast_cache::cached_hashes();
    let wanted = &hashes[..hashes.len().min(limit.unwrap_or(usize::MAX))];
    let before: u64 = [Kind::PreRaster, Kind::Fragment].iter().map(|&k| library::counts(k).cache_hits).sum();
    let next = AtomicUsize::new(0);
    let counts = [const { AtomicUsize::new(0) }; 6]; // vertex, rect, pixel, other, mesh, compute
    let binary_counts = [const { AtomicUsize::new(0) }; 2]; // published, already cached
    let publish_binaries = victory_vulkan::pipeline_binary::active(device);
    let compute_cache = crate::pipeline::vk_cache::compute_cache(device);
    let refused = Mutex::new(Vec::new());
    let (done, last) = (AtomicUsize::new(0), Mutex::new(began));
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, wanted.len().max(1)) {
            s.spawn(|| {
                while let Some(hash) = wanted.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let Some(translation) = victory_shaders::fast_cache::load_spirv(hash) else {
                        counts[3].fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    let made = match victory_shaders::fast_cache::execution_model(&translation.spirv) {
                        Some(0) => vec![
                            (0, parts::pre_raster(device, layout, hash, &translation, false)),
                            (1, parts::pre_raster(device, layout, hash, &translation, true)),
                        ],
                        Some(4) => vec![(2, parts::fragment(device, layout, hash, &translation))],
                        Some(5365) => {
                            vec![(4, parts::pre_raster_mesh(device, layout, hash, &translation))]
                        }
                        Some(5) => {
                            let spirv_bytes = translation.spirv.len();
                            let _big_guard = (spirv_bytes > crate::pipeline::compute::SERIALIZED_SPIRV)
                                .then(crate::pipeline::async_make::big_compile_lock);
                            if publish_binaries {
                                let outcome = device.shader_module(&translation.spirv).and_then(|module| {
                                    victory_vulkan::pipeline_binary::publish_compute(
                                        device,
                                        layout,
                                        &module,
                                        cache.handle(),
                                    )
                                });
                                match outcome {
                                    Ok(true) => _ = binary_counts[0].fetch_add(1, Ordering::Relaxed),
                                    Ok(false) => _ = binary_counts[1].fetch_add(1, Ordering::Relaxed),
                                    Err(why) => refused.lock().push((hash.clone(), why)),
                                }
                            } else if let Some(cc) = compute_cache {
                                let outcome = device.shader_module(&translation.spirv).and_then(|module| {
                                    victory_vulkan::pipeline::Pipeline::compute(
                                        device,
                                        layout,
                                        &module,
                                        cc.handle(),
                                    )
                                });
                                match outcome {
                                    Ok(_) => _ = counts[5].fetch_add(1, Ordering::Relaxed),
                                    Err(why) => refused.lock().push((hash.clone(), why)),
                                }
                            } else {
                                counts[3].fetch_add(1, Ordering::Relaxed);
                            }
                            drop(_big_guard);
                            if spirv_bytes > 64 * 1024 {
                                victory_core::arena::trim();
                            } else {
                                victory_core::arena::trim_soon();
                            }
                            checkpoint(&last, began, &done, wanted.len(), cache);
                            continue;
                        }
                        _ => {
                            counts[3].fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                    };
                    // The part itself is dropped: what is kept is the cache's copy.
                    for (at, part) in made {
                        match part {
                            Ok(_) => _ = counts[at].fetch_add(1, Ordering::Relaxed),
                            Err(why) => refused.lock().push((hash.clone(), why)),
                        }
                    }
                    checkpoint(&last, began, &done, wanted.len(), cache);
                }
            });
        }
    });
    let after: u64 = [Kind::PreRaster, Kind::Fragment].iter().map(|&k| library::counts(k).cache_hits).sum();
    let written = cache.save()?;
    if let Some(cc) = compute_cache {
        let _ = cc.save();
    }
    let mut refused = refused.into_inner();
    refused.sort();
    let [vertex, rect, pixel, other, mesh, compute] = counts.map(AtomicUsize::into_inner);
    let [binaries, binaries_cached] = binary_counts.map(AtomicUsize::into_inner);
    Ok(Report {
        translations: hashes.len(),
        asked: wanted.len(),
        vertex,
        rect,
        pixel,
        mesh,
        compute,
        cached: after - before,
        other,
        binaries,
        binaries_cached,
        refused,
        seconds: began.elapsed().as_secs_f64(),
        cache: cache.path().map(PathBuf::from),
        written,
    })
}

/// After each translation: every 30 s, one thread prints how far the step is
/// and writes the cache. The title's big shaders take the driver seconds each,
/// so a whole archive is tens of minutes, and a step stopped before the end
/// used to keep nothing (measured: 16,881 translations, 20 min at 28 threads,
/// no line and no file written).
fn checkpoint(
    last: &Mutex<std::time::Instant>,
    began: std::time::Instant,
    done: &AtomicUsize,
    of: usize,
    cache: &victory_vulkan::cache::Cache,
) {
    let n = done.fetch_add(1, Ordering::Relaxed) + 1;
    {
        let Some(mut last) = last.try_lock() else { return };
        if last.elapsed() < std::time::Duration::from_secs(30) {
            return;
        }
        *last = std::time::Instant::now();
    }
    let written = cache.save().map_or_else(|e| format!("not written: {e}"), |w| if w { "written" } else { "unchanged" }.to_owned());
    println!("libraries      {n} of {of} translations, {:.0} s, cache {written}", began.elapsed().as_secs_f64());
}

impl Report {
    /// Lines for the terminal.
    pub fn lines(&self) -> Vec<String> {
        let mut out = vec![
            format!(
                "libraries      {} vertex (+{} with the rectangle stage), {} mesh, {} pixel, {} compute from {} of {} translations \
                 ({} already in the cache, {} of another stage), {:.1} s",
                self.vertex, self.rect, self.mesh, self.pixel, self.compute, self.asked, self.translations, self.cached, self.other, self.seconds
            ),
            format!(
                "cache          {} ({})",
                self.cache.as_ref().map_or_else(|| "none".to_owned(), |p| p.display().to_string()),
                if self.written { "written" } else { "nothing to write" }
            ),
        ];
        if self.binaries > 0 || self.binaries_cached > 0 {
            out.push(format!(
                "binaries       {} compute published ({} already in store)",
                self.binaries, self.binaries_cached
            ));
        }
        out.extend(self.refused.iter().take(20).map(|(hash, why)| format!("  refused      {hash}: {why}")));
        if self.refused.len() > 20 {
            out.push(format!("  refused      ... {} more", self.refused.len() - 20));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::Report;

    #[test]
    fn report_lines_include_binaries_only_when_present() {
        let _serial = crate::test_serial::lock();
        let bare = Report::default().lines();
        assert!(!bare.iter().any(|l| l.starts_with("binaries")));
        let with = Report {
            binaries: 3,
            binaries_cached: 2,
            ..Report::default()
        }
        .lines();
        assert!(with.iter().any(|l| l == "binaries       3 compute published (2 already in store)"));
    }
}
