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
    pub cached: u64,
    /// Translations of another stage (compute, geometry), or unreadable.
    pub other: usize,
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
    let counts = [const { AtomicUsize::new(0) }; 4]; // vertex, rect, pixel, other
    let refused = Mutex::new(Vec::new());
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
                }
            });
        }
    });
    let after: u64 = [Kind::PreRaster, Kind::Fragment].iter().map(|&k| library::counts(k).cache_hits).sum();
    let written = cache.save()?;
    let mut refused = refused.into_inner();
    refused.sort();
    let [vertex, rect, pixel, other] = counts.map(AtomicUsize::into_inner);
    Ok(Report {
        translations: hashes.len(),
        asked: wanted.len(),
        vertex,
        rect,
        pixel,
        cached: after - before,
        other,
        refused,
        seconds: began.elapsed().as_secs_f64(),
        cache: cache.path().map(PathBuf::from),
        written,
    })
}

impl Report {
    /// Lines for the terminal.
    pub fn lines(&self) -> Vec<String> {
        let mut out = vec![
            format!(
                "libraries      {} vertex (+{} with the rectangle stage), {} pixel parts from {} of {} translations \
                 ({} already in the cache, {} of another stage), {:.1} s",
                self.vertex, self.rect, self.pixel, self.asked, self.translations, self.cached, self.other, self.seconds
            ),
            format!(
                "cache          {} ({})",
                self.cache.as_ref().map_or_else(|| "none".to_owned(), |p| p.display().to_string()),
                if self.written { "written" } else { "nothing to write" }
            ),
        ];
        out.extend(self.refused.iter().take(20).map(|(hash, why)| format!("  refused      {hash}: {why}")));
        if self.refused.len() > 20 {
            out.push(format!("  refused      ... {} more", self.refused.len() - 20));
        }
        out
    }
}
