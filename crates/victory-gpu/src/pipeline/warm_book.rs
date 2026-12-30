//! Portable pipeline book persistence (`known-pipelines.bin` + `known-shaders.bin`,
//! on by default unless `VICTORY_PIPELINE_BOOK=0`) and in-process background
//! [`Lane::Warm`] shader warm-up with lock-free [`WarmStatus`] progress.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use parking_lot::Mutex;
use rustc_hash::FxHashSet;

#[path = "warm_book_fast.rs"]
mod fast;
#[path = "warm_book_v3.rs"]
pub(crate) mod v3;

pub(crate) fn stage_cached_index() -> Option<v3::StageCachedIndex> {
    v3::StageCachedIndex::scan_active()
}

pub(crate) use v3::{
    boot_fast_v3_enabled, boot_world_now, tex_make_batch_for, tex_make_steady_batch_max,
    tex_make_workers_for,
};

use super::Shader;
use super::async_make::{self, Lane};
use super::warm_tally::{self, Tally};
use super::record::{Book, PIPELINES, SHADERS, STAGES, walk_pipelines, walk_shaders};

/// Lock-free status snapshot for the overlay status line (`PLAN_UX.md` Step 5).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WarmStatus {
    pub active: bool,
    pub done: usize,
    pub total: usize,
    pub refused: usize,
    pub eta_secs: Option<u64>,
}

impl WarmStatus {
    /// Formats `"Preparing shaders · 1,240 of 3,180 · about 3 min"`, or empty
    /// when inactive or complete (`done >= total`).
    pub fn format_line(&self) -> String {
        if !self.active || self.total == 0 || self.done >= self.total {
            return String::new();
        }
        let done_str = fast::format_thousands(self.done);
        let total_str = fast::format_thousands(self.total);
        match self.eta_secs {
            Some(secs) => {
                let eta = fast::format_eta(secs);
                format!("Preparing shaders · {done_str} of {total_str} · {eta}")
            }
            None => format!("Preparing shaders · {done_str} of {total_str}"),
        }
    }
}

static WARM_STATUS: OnceLock<ArcSwap<WarmStatus>> = OnceLock::new();

fn status_cell() -> &'static ArcSwap<WarmStatus> {
    WARM_STATUS.get_or_init(|| ArcSwap::from_pointee(WarmStatus::default()))
}

/// Lock-free per-frame read of in-process shader warm-up progress.
pub fn warm_status() -> arc_swap::Guard<Arc<WarmStatus>> {
    status_cell().load()
}

fn publish_status(status: WarmStatus) {
    status_cell().store(Arc::new(status));
}

/// Computes ETA in seconds from measured throughput after at least 20 items.
pub(crate) fn compute_eta_secs(done: usize, total: usize, elapsed: Duration) -> Option<u64> {
    if done < 20 || total <= done {
        return None;
    }
    let secs = elapsed.as_secs_f64();
    if secs <= 0.001 {
        return None;
    }
    let rate = done as f64 / secs;
    if rate <= 0.0 {
        return None;
    }
    Some(((total - done) as f64 / rate).ceil() as u64)
}

/// Whether pipeline book recording & in-process warming is enabled
/// (default ON; `VICTORY_PIPELINE_BOOK=0` disables).
pub fn book_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_PIPELINE_BOOK").is_some_and(|v| v == "0"))
}

pub(crate) fn default_book_dir() -> Option<PathBuf> {
    if let Some(custom) = std::env::var_os("VICTORY_PIPELINE_BOOK_DIR")
        && !custom.is_empty()
    {
        return Some(PathBuf::from(custom));
    }
    victory_core::Config::load()
        .ok()?
        .cache_subdir("pipeline-book")
        .ok()
}

struct BookWriter {
    dir: PathBuf,
    keys: FxHashSet<[u8; 16]>,
    shaders: FxHashSet<[u8; 32]>,
    pending_shaders: Vec<u8>,
    pending_pipelines: Vec<u8>,
}

impl BookWriter {
    fn open(dir: PathBuf) -> Option<Self> {
        std::fs::create_dir_all(&dir).ok()?;
        let mut keys = FxHashSet::default();
        let mut shaders = FxHashSet::default();
        let shaders_end = walk_shaders(&dir, |_, hash, _, _| {
            shaders.insert(hash);
        });
        let pipelines_end = walk_pipelines(&dir, |_, entry| {
            if let Some(k) = entry.first_chunk::<16>() {
                keys.insert(*k);
            }
        });
        for (file, end) in [(SHADERS, shaders_end), (PIPELINES, pipelines_end)] {
            let p = dir.join(file);
            if std::fs::metadata(&p).is_ok_and(|m| m.len() > end)
                && let Ok(f) = std::fs::OpenOptions::new().write(true).open(&p)
            {
                let _ = f.set_len(end);
            }
        }
        Some(Self {
            dir,
            keys,
            shaders,
            pending_shaders: Vec::new(),
            pending_pipelines: Vec::new(),
        })
    }

    fn note(&mut self, key: [u8; 16], shaders: &[Arc<Shader>]) {
        if shaders.is_empty() || !self.keys.insert(key) {
            return;
        }
        let mut entry = Vec::with_capacity(18 + shaders.len() * 33);
        entry.extend_from_slice(&key);
        entry.push(shaders.len().min(u8::MAX as usize) as u8);
        for s in shaders.iter().take(u8::MAX as usize) {
            let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u8;
            let mut h32 = [0u8; 32];
            h32[..16].copy_from_slice(victory_core::hash::hash(s.container()).as_bytes());
            entry.push(stage);
            entry.extend_from_slice(&h32);
            if self.shaders.insert(h32) {
                let bytes = s.container();
                self.pending_shaders.push(stage);
                self.pending_shaders.extend_from_slice(&h32);
                self.pending_shaders
                    .extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                self.pending_shaders.extend_from_slice(bytes);
            }
        }
        entry.push(0); // concise warm entry (state optional)
        self.pending_pipelines
            .extend_from_slice(&(entry.len() as u32).to_le_bytes());
        self.pending_pipelines.extend_from_slice(&entry);
    }

    fn flush(&mut self) {
        fast::append_file(&self.dir.join(SHADERS), &mut self.pending_shaders);
        fast::append_file(&self.dir.join(PIPELINES), &mut self.pending_pipelines);
    }
}

static WRITER: OnceLock<Option<Mutex<BookWriter>>> = OnceLock::new();

fn writer() -> Option<&'static Mutex<BookWriter>> {
    WRITER
        .get_or_init(|| {
            if !book_enabled() {
                return None;
            }
            let dir = default_book_dir()?;
            let bw = BookWriter::open(dir)?;
            let _ = std::thread::Builder::new()
                .name("pipeline-book-flush".into())
                .spawn(|| loop {
                    std::thread::sleep(Duration::from_secs(2));
                    flush_book();
                });
            Some(Mutex::new(bw))
        })
        .as_ref()
}

/// Records a newly bound pipeline into `known-pipelines.bin` in first-use order.
pub(crate) fn note_first_bind(key: [u8; 16], shaders: &[Arc<Shader>]) {
    let Some(w) = writer() else {
        return;
    };
    w.lock().note(key, shaders);
}

/// Flushes buffered pipeline book writes to disk.
pub fn flush_book() {
    if let Some(Some(w)) = WRITER.get() {
        w.lock().flush();
    }
}

static REFUSED_KEYS: OnceLock<Mutex<FxHashSet<String>>> = OnceLock::new();

fn refused_set() -> &'static Mutex<FxHashSet<String>> {
    REFUSED_KEYS.get_or_init(|| Mutex::new(FxHashSet::default()))
}

/// Starts feeding [`Lane::Warm`] with recorded pipelines from `book_dir` in
/// first-use order. Never retries entries that refused during this run.
pub fn start_warm_from_dir(book_dir: PathBuf) {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if !book_enabled() || STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    async_make::submit_to(
        Lane::Warm,
        Box::new(move || warm_book_blocking(&book_dir)),
    );
}

fn hash16_hex(hash: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(16);
    for &b in &hash[..8] {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

pub(super) use fast::{
    in_world_enabled, in_world_enabled_from, max_container_bytes, max_container_bytes_from,
    should_skip_large, should_skip_rt_shader, skip_rt_enabled, skip_rt_enabled_from,
};

fn clear_refused_keys() {
    let n = {
        let mut r = refused_set().lock();
        let len = r.len();
        *r = FxHashSet::default();
        len
    };
    crate::target::alias_census::mem_slim_v3::mem_seriesx_v4::note_dead_cache_dropped(n as u64);
    crate::target::alias_census::mem_slim_v3::mem_seriesx_v4::purge_after_boot_phase("warm_book");
}

pub(crate) fn warm_book_blocking(book_dir: &Path) {
    // Ensure lowest scheduling priority even if SCHED_IDLE is refused by the host.
    crate::host_os::idle_priority();
    crate::host_os::lowest_priority();

    let allow_world = in_world_enabled();
    if !allow_world && super::bg_world::world_now() {
        tracing::info!("warm book skipped: in-world gameplay already active (VICTORY_WARM_BOOK_IN_WORLD=1 keeps running)");
        publish_status(WarmStatus::default());
        return;
    }

    let mut book = Book::open(book_dir);
    let mut entries = Vec::new();
    book.for_each(|_, rec| {
        entries.push(rec.clone());
        true
    });
    let total = entries.len();
    if total == 0 || !super::boot_warm::wait_for_device_settings() {
        publish_status(WarmStatus::default());
        return;
    }
    let v3_mode = super::store_prefetch::boot_fast_v2::v3::enabled();
    let fast_mode = fast::enabled() || v3_mode;
    let rt_max = if fast_mode { fast::rt_max_bytes() } else { 0 };
    if fast_mode {
        fast::prioritize_entries(&mut entries);
    }
    let mut known_non_dxbc = if fast_mode {
        fast::load_non_dxbc(book_dir)
    } else {
        FxHashSet::default()
    };
    let mut cached_idx = if fast_mode {
        v3::StageCachedIndex::scan_active()
    } else {
        None
    };
    let mut fast_counts = fast::FastCounters::default();
    let began = Instant::now();
    publish_status(WarmStatus {
        active: true,
        done: 0,
        total,
        refused: 0,
        eta_secs: None,
    });
    let mut tally = Tally { total, ..Tally::default() };
    tracing::info!(fast = fast_mode, v3 = v3_mode, "warm book started {}", tally.describe(0));

    let skip_rt = skip_rt_enabled();
    let max_bytes = max_container_bytes();
    if v3_mode {
        let cfg = v3::WarmV3Config { rt_max, max_bytes, skip_rt, allow_world };
        let (done, translated, cached, refused, stopped) = v3::run_warm_v3(
            book_dir, &book, &entries, &mut cached_idx, &mut known_non_dxbc, cfg, refused_set(), began,
        );
        tally.done = done;
        tally.translated = translated;
        tally.cached = cached;
        tally.refused = refused;
        if stopped {
            tracing::info!(done, total, ms = began.elapsed().as_millis() as u64, "warm book stopped: in-world gameplay started (VICTORY_WARM_BOOK_IN_WORLD=1 keeps running)");
        }
        tracing::info!("warm book finished {}", tally.describe(began.elapsed().as_millis() as u64));
        publish_status(WarmStatus { active: false, done, total, refused, eta_secs: None });
        // Drop dead boot-time book structures and refused-key set before purging mimalloc.
        drop(entries);
        drop(cached_idx);
        drop(known_non_dxbc);
        drop(book);
        clear_refused_keys();
        return;
    }
    let mut shader_file = book.open_shaders();
    let mut seen_shaders = rustc_hash::FxHashSet::<[u8; 32]>::default();
    let mut skipped_rt = 0usize;
    let mut skipped_large = 0usize;
    let mut stopped_in_world = false;
    let mut done = 0usize;
    let mut refused = 0usize;
    let mut last_status_publish = Instant::now();
    'entries: for rec in entries {
        if !allow_world && super::bg_world::world_now() {
            stopped_in_world = true;
            break;
        }
        // `Lane::Warm` runs SCHED_IDLE / nice 19, yielding to graphics compiles
        // and stopping cleanly once in-world gameplay starts.
        let mut republished = Instant::now();
        while async_make::graphics_busy() {
            if !allow_world && super::bg_world::world_now() {
                stopped_in_world = true;
                break 'entries;
            }
            std::thread::sleep(Duration::from_millis(25));
            if republished.elapsed() >= Duration::from_secs(1) {
                republished = Instant::now();
                publish_status(WarmStatus {
                    active: true,
                    done,
                    total,
                    refused,
                    eta_secs: compute_eta_secs(done, total, began.elapsed()),
                });
            }
        }
        // `VICTORY_BG_PRECOMPILE_HOT=1`: what a bind waits for goes before the book.
        while (allow_world || !super::bg_world::world_now())
            && (!fast_mode || !async_make::graphics_busy())
            && super::hot_translate::serve_one()
        {}
        if !allow_world && super::bg_world::world_now() {
            stopped_in_world = true;
            break;
        }
        if (!fast_mode || fast::refused_any()) && refused_set().lock().contains(&rec.key) {
            done += 1;
            continue;
        }
        let rt_enabled = super::pc_graphics::raytracing_enabled();
        let mut failed = false;
        let mut did_translate = false;
        for &(stage, ref hash) in &rec.shaders {
            if !allow_world && super::bg_world::world_now() {
                stopped_in_world = true;
                break 'entries;
            }
            if !seen_shaders.insert(*hash) {
                continue;
            }
            if fast_mode && known_non_dxbc.contains(hash) {
                fast_counts.skipped_non_dxbc += 1;
                failed = true;
                break;
            }
            let hex_buf = fast::hash16_buf(hash);
            let hex16 = fast::hash16_str(&hex_buf);
            if should_skip_rt_shader(stage, hex16, rt_enabled, skip_rt) {
                skipped_rt += 1;
                continue;
            }
            let clen = book.container_len(hash);
            if clen.is_some_and(|len| should_skip_large(len, max_bytes)) {
                skipped_large += 1;
                continue;
            }
            let is_cached = match cached_idx.as_ref() {
                Some(idx) => idx.contains_record_stage(stage, &hex_buf),
                None => victory_shaders::fast_cache::is_cached(hex16),
            };
            if is_cached {
                warm_tally::note(true);
                tally.cached += 1;
                continue;
            }
            if fast_mode
                && clen.is_some_and(|len| fast::should_skip_rt_large(stage, hex16, len, rt_max))
            {
                fast_counts.skipped_rt_large += 1;
                continue;
            }
            let bytes = if fast_mode {
                match fast::read_valid_dxbc(&book, &mut shader_file, hash, max_bytes) {
                    Ok(Some(b)) => b,
                    Ok(None) => {
                        skipped_large += 1;
                        continue;
                    }
                    Err(is_non_dxbc) => {
                        if is_non_dxbc && known_non_dxbc.insert(*hash) {
                            fast_counts.skipped_non_dxbc += 1;
                            fast_counts.non_dxbc_dirty = true;
                        }
                        failed = true;
                        break;
                    }
                }
            } else {
                let Some(b) = (match shader_file.as_mut() {
                    Some(file) => book.read_container(file, hash),
                    None => book.container(hash),
                }) else {
                    failed = true;
                    break;
                };
                if should_skip_large(b.len(), max_bytes) {
                    skipped_large += 1;
                    continue;
                }
                b
            };
            did_translate = true;
            match victory_shaders::fast_cache::precompile_container(&bytes) {
                Ok(hit) => {
                    warm_tally::note(hit);
                    if let Some(idx) = cached_idx.as_mut() {
                        idx.insert_record_stage(stage, hex_buf);
                    }
                    if hit { tally.cached += 1 } else { tally.translated += 1 }
                }
                Err(_) => {
                    failed = true;
                    break;
                }
            }
        }
        if failed {
            refused += 1;
            fast::mark_refused_any();
            refused_set().lock().insert(rec.key);
        }
        done += 1;
        tally.done = done;
        tally.refused = refused;
        if warm_tally::progress_due(done) {
            tracing::info!("warm book progress {}", tally.describe(began.elapsed().as_millis() as u64));
        }
        if done == total || done.is_multiple_of(16) || last_status_publish.elapsed() >= Duration::from_millis(250) {
            last_status_publish = Instant::now();
            publish_status(WarmStatus {
                active: done < total,
                done,
                total,
                refused,
                eta_secs: compute_eta_secs(done, total, began.elapsed()),
            });
        }
        if !fast_mode || did_translate {
            victory_core::arena::trim_thread_soon();
        }
    }
    if fast_mode && fast_counts.non_dxbc_dirty {
        fast::save_non_dxbc(book_dir, &known_non_dxbc);
    }
    tally.done = done;
    tally.refused = refused;
    if skipped_rt > 0 {
        tracing::info!(skipped_rt, "warm book skipped RT-policy compute shaders (VICTORY_RAYTRACING=off)");
    }
    if fast_counts.skipped_non_dxbc > 0 {
        tracing::info!(skipped_non_dxbc = fast_counts.skipped_non_dxbc, "warm book fast-skipped non-DXBC blobs");
    }
    if fast_counts.skipped_rt_large > 0 {
        tracing::info!(
            skipped_rt_large = fast_counts.skipped_rt_large,
            rt_max_kib = rt_max / 1024,
            "warm book skipped large uncached RT-policy compute shaders during live fast warm"
        );
    }
    if skipped_large > 0 {
        tracing::info!(skipped_large, max_kib = max_bytes / 1024, "warm book skipped giant shader containers during live warm");
    }
    if stopped_in_world {
        tracing::info!(
            done,
            total,
            ms = began.elapsed().as_millis() as u64,
            "warm book stopped: in-world gameplay started (VICTORY_WARM_BOOK_IN_WORLD=1 keeps running)"
        );
    }
    tracing::info!("warm book finished {}", tally.describe(began.elapsed().as_millis() as u64));
    publish_status(WarmStatus {
        active: false,
        done,
        total,
        refused,
        eta_secs: None,
    });
    drop(cached_idx);
    drop(known_non_dxbc);
    drop(seen_shaders);
    drop(book);
    drop(shader_file);
    clear_refused_keys();
}

/// Entry point (`PrepareAllShaders`) warming all translated shader libraries
/// across CPU threads before title startup.
pub fn prepare_all_shaders(
    device: &victory_vulkan::device::Device,
    threads: Option<usize>,
    limit: Option<usize>,
) -> Result<super::linked::precompile::Report, String> {
    let n = threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map_or(4, |c| c.get())
            .max(1)
    });
    super::linked::precompile::libraries(device, n, limit)
}

#[cfg(test)]
#[path = "warm_book_tests.rs"]
mod tests;
