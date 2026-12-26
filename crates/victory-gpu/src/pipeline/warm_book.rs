//! Portable pipeline book persistence (`known-pipelines.bin` + `known-shaders.bin`,
//! on by default unless `VICTORY_PIPELINE_BOOK=0`) and in-process background
//! [`Lane::Warm`] shader warm-up with lock-free [`WarmStatus`] progress.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use parking_lot::Mutex;
use rustc_hash::FxHashSet;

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
        let done_str = format_thousands(self.done);
        let total_str = format_thousands(self.total);
        match self.eta_secs {
            Some(secs) => {
                let eta = format_eta(secs);
                format!("Preparing shaders · {done_str} of {total_str} · {eta}")
            }
            None => format!("Preparing shaders · {done_str} of {total_str}"),
        }
    }
}

fn format_thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.bytes().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch as char);
    }
    out.chars().rev().collect()
}

fn format_eta(secs: u64) -> String {
    if secs < 60 {
        return "< 1 min".to_owned();
    }
    let mins = (secs + 30) / 60;
    if mins < 60 {
        return format!("about {mins} min");
    }
    let hrs = mins / 60;
    let rem = mins % 60;
    if rem == 0 {
        format!("about {hrs} hr")
    } else {
        format!("about {hrs} hr {rem} min")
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
        append_file(&self.dir.join(SHADERS), &mut self.pending_shaders);
        append_file(&self.dir.join(PIPELINES), &mut self.pending_pipelines);
    }
}

fn append_file(path: &Path, buf: &mut Vec<u8>) {
    if buf.is_empty() {
        return;
    }
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        && f.write_all(buf).is_ok()
    {
        buf.clear();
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

fn skip_rt_enabled_from(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// `VICTORY_WARM_BOOK_SKIP_RT` (default ON; `0`/`off`/`false` disables).
fn skip_rt_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_WARM_BOOK_SKIP_RT").ok();
        skip_rt_enabled_from(raw.as_deref())
    })
}

fn in_world_enabled_from(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true")
    )
}

/// `VICTORY_WARM_BOOK_IN_WORLD` (default OFF; `1`/`on`/`true` keeps warming during gameplay).
fn in_world_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_WARM_BOOK_IN_WORLD").ok();
        in_world_enabled_from(raw.as_deref())
    })
}

const DEFAULT_MAX_CONTAINER_KIB: usize = 256;

fn max_container_bytes_from(raw: Option<&str>) -> usize {
    let kib = match raw.map(str::trim) {
        None | Some("") => DEFAULT_MAX_CONTAINER_KIB,
        Some(v) => v.parse::<usize>().unwrap_or(DEFAULT_MAX_CONTAINER_KIB),
    };
    kib.saturating_mul(1024)
}

/// `VICTORY_WARM_BOOK_MAX_CONTAINER_KIB` (default `256` KiB; `0` = no limit).
fn max_container_bytes() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        let raw = std::env::var("VICTORY_WARM_BOOK_MAX_CONTAINER_KIB").ok();
        max_container_bytes_from(raw.as_deref())
    })
}

fn should_skip_rt_shader(stage: u8, hex16: &str, rt_enabled: bool, skip_rt: bool) -> bool {
    if stage != 5 || rt_enabled || !skip_rt {
        return false;
    }
    victory_shaders::names::name_of(hex16)
        .is_some_and(|name| super::pc_graphics::is_skipped_when_rt_off(&name))
}

fn should_skip_large(len: usize, max_bytes: usize) -> bool {
    max_bytes != 0 && len > max_bytes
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
    let began = Instant::now();
    publish_status(WarmStatus {
        active: true,
        done: 0,
        total,
        refused: 0,
        eta_secs: None,
    });
    let mut tally = Tally { total, ..Tally::default() };
    tracing::info!("warm book started {}", tally.describe(0));

    let mut shader_file = book.open_shaders();
    let mut seen_shaders = rustc_hash::FxHashSet::<[u8; 32]>::default();
    let skip_rt = skip_rt_enabled();
    let max_bytes = max_container_bytes();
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
        while (allow_world || !super::bg_world::world_now()) && super::hot_translate::serve_one() {}
        if !allow_world && super::bg_world::world_now() {
            stopped_in_world = true;
            break;
        }
        if refused_set().lock().contains(&rec.key) {
            done += 1;
            continue;
        }
        let rt_enabled = super::pc_graphics::raytracing_enabled();
        let mut failed = false;
        for &(stage, ref hash) in &rec.shaders {
            if !allow_world && super::bg_world::world_now() {
                stopped_in_world = true;
                break 'entries;
            }
            if !seen_shaders.insert(*hash) {
                continue;
            }
            let hex16 = hash16_hex(hash);
            if should_skip_rt_shader(stage, &hex16, rt_enabled, skip_rt) {
                skipped_rt += 1;
                continue;
            }
            if book.container_len(hash).is_some_and(|len| should_skip_large(len, max_bytes)) {
                skipped_large += 1;
                continue;
            }
            if victory_shaders::fast_cache::is_cached(&hex16) {
                warm_tally::note(true);
                tally.cached += 1;
                continue;
            }
            let bytes = match shader_file.as_mut() {
                Some(file) => book.read_container(file, hash),
                None => book.container(hash),
            };
            let Some(bytes) = bytes else {
                failed = true;
                break;
            };
            if should_skip_large(bytes.len(), max_bytes) {
                skipped_large += 1;
                continue;
            }
            match victory_shaders::fast_cache::precompile_container(&bytes) {
                Ok(hit) => {
                    warm_tally::note(hit);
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
        victory_core::arena::trim_thread_soon();
    }
    tally.done = done;
    tally.refused = refused;
    if skipped_rt > 0 {
        tracing::info!(skipped_rt, "warm book skipped RT-policy compute shaders (VICTORY_RAYTRACING=off)");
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
mod tests {
    use super::*;

    #[test]
    fn warm_status_formats_thousands_eta_and_hides_when_complete() {
        let _serial = crate::test_serial::lock();
        let mid = WarmStatus {
            active: true,
            done: 1240,
            total: 3180,
            refused: 2,
            eta_secs: Some(180),
        };
        assert_eq!(
            mid.format_line(),
            "Preparing shaders · 1,240 of 3,180 · about 3 min"
        );
        assert_eq!(compute_eta_secs(10, 100, Duration::from_secs(5)), None);
        assert_eq!(
            compute_eta_secs(20, 40, Duration::from_secs(10)),
            Some(10)
        );

        let done = WarmStatus {
            active: true,
            done: 3180,
            total: 3180,
            refused: 0,
            eta_secs: None,
        };
        assert_eq!(done.format_line(), "");
    }

    #[test]
    fn book_writer_appends_unique_pipelines_and_reads_back_in_order() {
        let _serial = crate::test_serial::lock();
        let dir = std::env::temp_dir().join(format!(
            "victory-warm-book-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let mut bw = BookWriter::open(dir.clone()).expect("open writer");
        let s1 = Arc::new(Shader {
            unordered: Default::default(),
            stage: "vertex",
            hash: OnceLock::new(),
            container: std::borrow::Cow::Owned(b"shader-one".to_vec()),
            inputs: OnceLock::new(),
            twin: None,
            module: None,
        });
        let s2 = Arc::new(Shader {
            unordered: Default::default(),
            stage: "pixel",
            hash: OnceLock::new(),
            container: std::borrow::Cow::Owned(b"shader-two".to_vec()),
            inputs: OnceLock::new(),
            twin: None,
            module: None,
        });
        bw.note([1u8; 16], &[Arc::clone(&s1), Arc::clone(&s2)]);
        // Duplicate key ignored; new key appended in first-use order.
        bw.note([1u8; 16], &[Arc::clone(&s1)]);
        bw.note([2u8; 16], &[Arc::clone(&s2)]);
        bw.flush();

        let mut book = Book::open(&dir);
        assert_eq!(book.shaders(), 2);
        assert_eq!(
            book.keys(),
            vec![
                "01010101010101010101010101010101",
                "02020202020202020202020202020202",
            ]
        );
        let mut order = Vec::new();
        book.for_each(|_, r| {
            order.push(r.key.clone());
            true
        });
        assert_eq!(order.len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hash16_hex_and_skip_rt_toggle() {
        let mut h = [0u8; 32];
        h[..8].copy_from_slice(&[0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef]);
        assert_eq!(hash16_hex(&h), "0123456789abcdef");

        assert!(skip_rt_enabled_from(None));
        assert!(skip_rt_enabled_from(Some("")));
        assert!(skip_rt_enabled_from(Some("1")));
        assert!(!skip_rt_enabled_from(Some("0")));
        assert!(!skip_rt_enabled_from(Some("off")));
        assert!(!skip_rt_enabled_from(Some("FALSE")));

        // Non-compute stages, RT-enabled, and skip-RT-disabled never skip.
        assert!(!should_skip_rt_shader(0, "0123456789abcdef", false, true));
        assert!(!should_skip_rt_shader(5, "0123456789abcdef", true, true));
        assert!(!should_skip_rt_shader(5, "0123456789abcdef", false, false));
    }

    #[test]
    fn in_world_and_max_container_toggles() {
        assert!(!in_world_enabled_from(None));
        assert!(!in_world_enabled_from(Some("")));
        assert!(!in_world_enabled_from(Some("0")));
        assert!(!in_world_enabled_from(Some("false")));
        assert!(in_world_enabled_from(Some("1")));
        assert!(in_world_enabled_from(Some(" on ")));
        assert!(in_world_enabled_from(Some("TRUE")));

        assert_eq!(max_container_bytes_from(None), 256 * 1024);
        assert_eq!(max_container_bytes_from(Some("")), 256 * 1024);
        assert_eq!(max_container_bytes_from(Some("bogus")), 256 * 1024);
        assert_eq!(max_container_bytes_from(Some("0")), 0);
        assert_eq!(max_container_bytes_from(Some(" 512 ")), 512 * 1024);

        assert!(!should_skip_large(1024 * 1024, 0), "0 disables cap");
        assert!(!should_skip_large(256 * 1024, 256 * 1024), "exact limit allowed");
        assert!(should_skip_large(256 * 1024 + 1, 256 * 1024), "over limit skipped");
    }
}
