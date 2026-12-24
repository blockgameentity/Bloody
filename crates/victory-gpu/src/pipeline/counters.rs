//! What the pipeline key costs, counted: how many pipelines a run builds and
//! how many of them differ in only one key field.
//!
//! The key (`vulkan::key_with_vertex`) is a string of shaders, pass formats,
//! topology, stride, blend, depth/stencil and input elements. A run's pipeline
//! count says nothing about which of those fields multiplies it; the question
//! behind `docs/vulkan-dynamic-state.md` is how many pipelines each field adds,
//! and how many would remain with some of them dynamic. Every *new* key is a
//! pipeline lookup that missed, so recording the fields at a miss sees every
//! distinct value there is.
//!
//! The harness kills a run with SIGKILL, so there is no exit to log at. With
//! `VICTORY_PIPELINE_STATS=<file>` the totals are rewritten at every miss (a
//! few hundred times a run, each next to a pipeline compile), and the file is
//! exact whenever the run ends. The same line goes to the log at each power of
//! two. A flat JSON object of numbers: `victory-harness` reads it back.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

use super::Shader;
use super::draw_state::State;

/// Every lookup of a pipeline by key, hit or miss.
static LOOKUPS: AtomicU64 = AtomicU64::new(0);

/// A bind asked for a pipeline.
pub(super) fn lookup() {
    LOOKUPS.fetch_add(1, Ordering::Relaxed);
}

#[derive(Default)]
struct Seen {
    keys: u64,
    vertex: HashSet<String>,
    pixel: HashSet<String>,
    pairs: HashSet<(String, String)>,
    shader_sets: HashSet<String>,
    colour: HashSet<Vec<i32>>,
    depth: HashSet<Option<i32>>,
    passes: HashSet<(Vec<i32>, Option<i32>)>,
    topologies: HashSet<u32>,
    rect: HashSet<(String, bool)>,
    strides: HashSet<u32>,
    blends: HashSet<Option<u32>>,
    depth_stencils: HashSet<Option<[u32; 3]>>,
    elements: HashSet<std::sync::Arc<[(u32, u32, u32)]>>,
    /// Shaders + pass formats + rectangle-ness: the key with every state
    /// field dynamic, the depth format kept.
    dynamic: HashSet<(String, Vec<i32>, Option<i32>, bool)>,
    /// The same with the depth format gone too.
    dynamic_no_depth: HashSet<(String, Vec<i32>, bool)>,
}

static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

/// A key that has not been made before is about to be.
pub(super) fn miss(
    draw: &State,
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
) {
    let mut set = String::new();
    let (mut vs, mut ps) = (String::new(), String::new());
    for shader in shaders {
        set.push_str(shader.stage);
        set.push(':');
        set.push_str(shader.hash());
        set.push(';');
        match shader.stage {
            "vertex" => vs = shader.hash().to_owned(),
            "pixel" => ps = shader.hash().to_owned(),
            _ => {}
        }
    }
    let rects = super::topology::of(topology).rects;
    let mut guard = SEEN.lock();
    let s = guard.get_or_insert_with(Seen::default);
    s.keys += 1;
    s.vertex.insert(vs.clone());
    s.pixel.insert(ps.clone());
    s.pairs.insert((vs.clone(), ps));
    s.colour.insert(color.to_vec());
    s.depth.insert(depth);
    s.passes.insert((color.to_vec(), depth));
    s.topologies.insert(topology);
    s.rect.insert((vs, rects));
    s.strides.insert(draw.stride.unwrap_or(0));
    s.blends.insert(draw.blend);
    s.depth_stencils.insert(draw.depth_stencil);
    s.elements.insert(std::sync::Arc::clone(&draw.elements));
    s.dynamic.insert((set.clone(), color.to_vec(), depth, rects));
    s.dynamic_no_depth.insert((set.clone(), color.to_vec(), rects));
    s.shader_sets.insert(set);
}

/// The totals as a flat JSON object. Field names are what the harness prints.
fn json(s: &Seen) -> String {
    let (made, refused) = super::vulkan::counts();
    let lookups = LOOKUPS.load(Ordering::Relaxed);
    let mut fields: Vec<(String, u64)> = [
        ("lookups", lookups),
        ("hits", lookups.saturating_sub(s.keys)),
        ("keys", s.keys),
        ("made", made),
        ("refused", refused),
        ("compute_refused", super::vulkan::compute_refused_count()),
        ("waited_for_pass", super::vulkan::waiting()),
        ("vertex_shaders", s.vertex.len() as u64),
        ("pixel_shaders", s.pixel.len() as u64),
        ("vs_ps_pairs", s.pairs.len() as u64),
        ("shader_sets", s.shader_sets.len() as u64),
        ("colour_formats", s.colour.len() as u64),
        ("depth_formats", s.depth.len() as u64),
        ("pass_shapes", s.passes.len() as u64),
        ("topologies", s.topologies.len() as u64),
        ("vs_rect_variants", s.rect.len() as u64),
        ("strides", s.strides.len() as u64),
        ("blends", s.blends.len() as u64),
        ("depth_stencils", s.depth_stencils.len() as u64),
        ("element_layouts", s.elements.len() as u64),
        ("keys_if_state_dynamic", s.dynamic.len() as u64),
        ("keys_if_state_and_depth_dynamic", s.dynamic_no_depth.len() as u64),
        ("pipeline_ms_total", super::vulkan::made_ms().0),
        ("pipeline_ms_max", super::vulkan::made_ms().1),
        ("cache_saves", super::vk_cache::saves()),
        ("pending_binds", super::vulkan::pending()),
        ("queue_fast_graphics", super::async_make::pending(super::async_make::Lane::FastGraphics)),
        ("queue_lighting", super::async_make::pending(super::async_make::Lane::Lighting)),
        ("queue_graphics", super::async_make::pending(super::async_make::Lane::Graphics)),
        ("queue_giant_graphics", super::async_make::pending(super::async_make::Lane::GiantGraphics)),
        ("queue_compute", super::async_make::pending(super::async_make::Lane::Compute)),
        ("queue_big_compute", super::async_make::pending(super::async_make::Lane::BigCompute)),
        ("queue_giant_compute", super::async_make::pending(super::async_make::Lane::GiantCompute)),
        ("giant_probe_hits", super::giant_probe::counts()[0]),
        ("giant_probe_misses", super::giant_probe::counts()[1]),
        ("giant_probe_unsupported", super::giant_probe::counts()[2]),
        ("giant_probe_errors", super::giant_probe::counts()[3]),
        ("giant_probe_us_total", super::giant_probe::counts()[4]),
        ("giant_probe_hit_us_max", super::giant_probe::counts()[5]),
    ]
    .into_iter()
    .map(|(name, n)| (name.to_owned(), n))
    .collect();
    // Pipeline libraries (default on, `victory_vulkan::pipeline_library`):
    // per kind, made, of those found in the pipeline cache, and the slowest.
    for kind in victory_vulkan::pipeline_library::Kind::ALL {
        let c = victory_vulkan::pipeline_library::counts(kind);
        let name = kind.name();
        fields.push((format!("gpl_{name}"), c.made));
        fields.push((format!("gpl_{name}_cached"), c.cache_hits));
        fields.push((format!("gpl_{name}_us_max"), c.us_max));
    }
    let body: Vec<String> = fields
        .iter()
        .map(|(name, n)| format!("\"{name}\":{n}"))
        .collect();
    format!("{{{}}}", body.join(","))
}

const DEFAULT_ASYNC_INTERVAL_MS: u64 = 100;
static LAST_LOGGED_KEYS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn async_publish_enabled_from(raw: Option<&str>) -> bool {
    raw.map(str::trim) != Some("0")
}

#[inline]
fn async_publish_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_PIPELINE_STATS_ASYNC").ok();
        async_publish_enabled_from(raw.as_deref())
    })
}

fn async_interval_from(raw: Option<&str>) -> std::time::Duration {
    let ms = raw
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_ASYNC_INTERVAL_MS);
    std::time::Duration::from_millis(ms)
}

fn async_interval() -> std::time::Duration {
    static D: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *D.get_or_init(|| {
        let raw = std::env::var("VICTORY_PIPELINE_STATS_INTERVAL_MS").ok();
        async_interval_from(raw.as_deref())
    })
}

fn write_stats_file_to(path: &std::path::Path, text: &str) {
    // Written beside and renamed over, so a reader that arrives mid-write
    // (or a SIGKILL during it) sees the previous complete file.
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, text).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

fn write_stats_file(text: &str) {
    if let Some(path) = std::env::var_os("VICTORY_PIPELINE_STATS").filter(|p| !p.is_empty()) {
        write_stats_file_to(std::path::Path::new(&path), text);
    }
}

#[derive(Default)]
struct WriterState {
    dirty: bool,
    epoch: u64,
    written_epoch: u64,
    writes: u64,
    stop: bool,
}

struct StatsWriter {
    state: Mutex<WriterState>,
    wake: parking_lot::Condvar,
    flushed: parking_lot::Condvar,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl StatsWriter {
    fn start(
        interval: std::time::Duration,
        snapshot: impl Fn() -> Option<String> + Send + 'static,
        sink: impl Fn(&str) + Send + 'static,
    ) -> std::sync::Arc<Self> {
        let writer = std::sync::Arc::new(Self {
            state: Mutex::new(WriterState::default()),
            wake: parking_lot::Condvar::new(),
            flushed: parking_lot::Condvar::new(),
            thread: Mutex::new(None),
        });
        let bg = std::sync::Arc::clone(&writer);
        let handle = std::thread::Builder::new()
            .name("pipeline-stats".into())
            .spawn(move || {
                loop {
                    let target_epoch = {
                        let mut st = bg.state.lock();
                        while !st.dirty && !st.stop {
                            bg.wake.wait(&mut st);
                        }
                        if !st.dirty && st.stop {
                            break;
                        }
                        st.dirty = false;
                        st.epoch
                    };
                    if let Some(text) = snapshot() {
                        sink(&text);
                        let mut st = bg.state.lock();
                        st.written_epoch = st.written_epoch.max(target_epoch);
                        st.writes += 1;
                        bg.flushed.notify_all();
                    } else {
                        let mut st = bg.state.lock();
                        st.written_epoch = st.written_epoch.max(target_epoch);
                        bg.flushed.notify_all();
                    }
                    if !interval.is_zero() {
                        let deadline = std::time::Instant::now() + interval;
                        let mut st = bg.state.lock();
                        while !st.stop {
                            let Some(rem) =
                                deadline.checked_duration_since(std::time::Instant::now())
                            else {
                                break;
                            };
                            if bg.wake.wait_for(&mut st, rem).timed_out() {
                                break;
                            }
                        }
                    }
                }
            })
            .ok();
        *writer.thread.lock() = handle;
        writer
    }

    #[inline]
    fn notify(&self) {
        let mut st = self.state.lock();
        st.dirty = true;
        st.epoch = st.epoch.wrapping_add(1);
        self.wake.notify_one();
    }

    #[cfg(test)]
    fn flush(&self) {
        let mut st = self.state.lock();
        let target = st.epoch;
        while st.written_epoch < target && !st.stop {
            self.flushed.wait(&mut st);
        }
    }

    #[cfg(test)]
    fn writes(&self) -> u64 {
        self.state.lock().writes
    }

    #[cfg(test)]
    fn shutdown(&self) {
        {
            let mut st = self.state.lock();
            st.stop = true;
            self.wake.notify_all();
        }
        if let Some(handle) = self.thread.lock().take() {
            let _ = handle.join();
        }
    }
}

fn global_writer() -> Option<&'static std::sync::Arc<StatsWriter>> {
    static WRITER: std::sync::OnceLock<Option<std::sync::Arc<StatsWriter>>> =
        std::sync::OnceLock::new();
    WRITER
        .get_or_init(|| {
            let path = std::env::var_os("VICTORY_PIPELINE_STATS").filter(|p| !p.is_empty())?;
            let path = std::path::PathBuf::from(path);
            Some(StatsWriter::start(
                async_interval(),
                || {
                    let guard = SEEN.lock();
                    guard.as_ref().map(json)
                },
                move |text| write_stats_file_to(&path, text),
            ))
        })
        .as_ref()
}

/// Writes the totals where `VICTORY_PIPELINE_STATS` says, and to the log at
/// each power of two keys. Called after the miss's pipeline is made, so
/// `made` and `refused` are current.
///
/// File I/O runs on a coalescing background writer thread by default so queue
/// release (`xqueue-release`) and pipeline workers never block on `fs::write`
/// / `fs::rename` (`VICTORY_PIPELINE_STATS_ASYNC=0` reverts to synchronous
/// writes, still performed after releasing `SEEN`).
pub(super) fn publish() {
    let async_on = async_publish_enabled();
    let (pow2, sync_text) = {
        let guard = SEEN.lock();
        let Some(s) = guard.as_ref() else { return };
        let is_new_pow2 = s.keys.is_power_of_two()
            && LAST_LOGGED_KEYS.swap(s.keys, Ordering::AcqRel) != s.keys;
        if is_new_pow2 {
            let text = json(s);
            let sync = (!async_on).then(|| text.clone());
            (Some((s.keys, text)), sync)
        } else if !async_on {
            (None, Some(json(s)))
        } else {
            (None, None)
        }
    };
    if let Some((keys, text)) = pow2 {
        tracing::info!(keys, counters = %text, "pipeline key counters");
    }
    if let Some(text) = sync_text {
        write_stats_file(&text);
    } else if let Some(writer) = global_writer() {
        writer.notify();
    }
}

/// Refreshes `VICTORY_PIPELINE_STATS` with current live queue depths (e.g. as
/// compute lanes drain) without re-logging the power-of-two graphics line.
pub(super) fn publish_queues() {
    if async_publish_enabled() {
        if let Some(writer) = global_writer() {
            writer.notify();
        }
        return;
    }
    let text = {
        let guard = SEEN.lock();
        let Some(s) = guard.as_ref() else { return };
        json(s)
    };
    write_stats_file(&text);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_totals_are_a_flat_object_of_numbers() {
        let _serial = crate::test_serial::lock();
        let text = json(&Seen::default());
        assert!(text.starts_with("{\"lookups\":") && text.ends_with('}'));
        assert!(text.contains("\"keys\":0,"));
        assert!(text.contains("\"queue_giant_compute\":"));
        assert!(!text.contains('['));
    }

    #[test]
    fn async_writer_switches_default_on_and_zero_reverts() {
        assert!(async_publish_enabled_from(None));
        assert!(async_publish_enabled_from(Some("")));
        assert!(async_publish_enabled_from(Some("1")));
        assert!(!async_publish_enabled_from(Some("0")));
        assert!(!async_publish_enabled_from(Some(" 0 ")));
        assert_eq!(async_interval_from(None), std::time::Duration::from_millis(DEFAULT_ASYNC_INTERVAL_MS));
        assert_eq!(async_interval_from(Some("0")), std::time::Duration::ZERO);
        assert_eq!(async_interval_from(Some("25")), std::time::Duration::from_millis(25));
    }

    #[test]
    fn async_stats_writer_is_non_blocking_coalesces_and_writes_atomically() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("pipeline-stats.json");
        let seq = std::sync::Arc::new(AtomicU64::new(0));
        let sink_path = path.clone();
        let sink_delay = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let bg_delay = std::sync::Arc::clone(&sink_delay);
        let bg_seq = std::sync::Arc::clone(&seq);

        let writer = StatsWriter::start(
            std::time::Duration::from_millis(20),
            move || Some(format!("{{\"keys\":{}}}", bg_seq.load(Ordering::Acquire))),
            move |text| {
                if bg_delay.swap(false, Ordering::AcqRel) {
                    std::thread::sleep(std::time::Duration::from_millis(60));
                }
                write_stats_file_to(&sink_path, text);
            },
        );

        let began = std::time::Instant::now();
        for i in 1..=50u64 {
            seq.store(i, Ordering::Release);
            writer.notify();
        }
        assert!(
            began.elapsed() < std::time::Duration::from_millis(30),
            "notify() must never block on slow disk sink: {:?}",
            began.elapsed()
        );
        writer.flush();
        assert_eq!(
            std::fs::read_to_string(&path).expect("stats file written"),
            "{\"keys\":50}"
        );
        assert!(
            writer.writes() < 50,
            "burst of 50 updates should coalesce (writes={})",
            writer.writes()
        );
        assert!(
            !path.with_extension("tmp").exists(),
            "atomic rename must leave no stray tmp file"
        );
        writer.shutdown();
    }
}

/// One line per 10 s tick (called by `list::indirect_stats`): how many
/// pipelines wait on the async compile lanes and how many binds are pending.
/// The harness' milestone detector reads `compile queue depth` from the log.
pub(crate) fn log_queue_depth() {
    let stranded = super::vulkan::stranded();
    super::sampler_state::log_stats();
    use super::async_make::{pending, Lane};
    let lanes = [
        Lane::FastGraphics,
        Lane::Lighting,
        Lane::Graphics,
        Lane::GiantGraphics,
        Lane::Compute,
        Lane::BigCompute,
        Lane::GiantCompute,
    ];
    let each: Vec<u64> = lanes.iter().map(|l| pending(*l)).collect();
    let total: u64 = each.iter().sum();
    let [probe_hits, probe_misses, ..] = super::giant_probe::counts();
    let (wanted, deferred) = super::async_make::pending_split();
    tracing::info!(
        frame = crate::frame::current(),
        queued = total,
        wanted,
        deferred,
        pending_binds = super::vulkan::pending(),
        fast = each[0],
        lighting = each[1],
        graphics = each[2],
        giant = each[3],
        compute = each[4],
        bigcompute = each[5],
        giantcompute = each[6],
        probe_hits,
        probe_misses,
        active = super::async_make::active(),
        stranded_running = stranded.0,
        stranded_finished = stranded.1,
        "compile queue depth"
    );
}

/// Total jobs queued on every compile lane (the settled-frame gate).
pub(crate) fn queue_total() -> u64 {
    use super::async_make::{pending, Lane};
    [Lane::FastGraphics, Lane::Lighting, Lane::Graphics, Lane::GiantGraphics, Lane::Compute, Lane::BigCompute, Lane::GiantCompute]
        .iter()
        .map(|l| pending(*l))
        .sum()
}
