//! A made pipeline's bookkeeping: its slot in `super::MADE`, the optimised
//! relink of a linked one, and the counters and frame-dump entry every made
//! pipeline gets.

use std::sync::atomic::Ordering;
// `std::sync::Mutex`: `finished` is a `std::sync::Condvar`, whose `wait`
// hands this guard back (AGENTS.md's exception).
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use victory_vulkan::pipeline::Pipeline;

use super::super::Shader;
use super::{COUNTS, MADE_US, layout_with_sets};

/// A pipeline's place in [`MADE`]: what it came to, and whether a worker has
/// been started for it (`super::async_make`).
#[derive(Default)]
pub(super) struct Slot {
    pub(super) cell: OnceLock<Option<Arc<Pipeline>>>,
    pub(super) started: std::sync::atomic::AtomicBool,
    /// Weighted count of binds that found this pipeline not made
    /// (`async_queue::note_blocked`): what its compile job is scored by.
    pub(super) blocked: Arc<std::sync::atomic::AtomicU64>,
    done: Mutex<bool>,
    finished: Condvar,
    /// A submission already waited [`wait_limit`] for this compile and it
    /// was not done: later submissions do not wait for it again.
    gave_up: std::sync::atomic::AtomicBool,
    /// A fast-linked pipeline's optimised relink (`super::super::linked::relinks`),
    /// bound instead once it is made. The fast one stays in `cell`: lists
    /// already recorded name it.
    better: OnceLock<Arc<Pipeline>>,
}

impl Slot {
    /// The pipeline a bind gets now, `None` while there is none or it was refused.
    pub(super) fn current(&self) -> Option<&Arc<Pipeline>> {
        self.better.get().or_else(|| self.cell.get()?.as_ref())
    }

    /// Waits only for a compile that was actually started, and at most
    /// [`wait_limit`]; a compile that outlived that once is not waited for
    /// again (its binds are null until it lands, as on a recording thread).
    ///
    /// Submission runs on the title's own thread (`ExecuteCommandLists`). An
    /// unbounded wait there sat behind a 10-17 s compute compile on the shared
    /// worker pool, the title's frame heartbeat stopped, and its hang watchdog
    /// wrote to null 30 s later (`+0x23cf683`, `target/loop/mips-3`: the
    /// submitting thread in this wait at both `--stacks-at 42,52`, `pipeline-0`
    /// inside `create_compute_pipelines`).
    pub(super) fn wait(&self) {
        self.wait_for(wait_limit());
    }

    /// Waits for a started compile up to `limit`.
    pub(super) fn wait_for(&self, limit: std::time::Duration) {
        if !self.started.load(Ordering::Acquire) || self.gave_up.load(Ordering::Acquire) {
            return;
        }
        let _budget = crate::counters::time(crate::counters::Stage::PipeWait);
        let deadline = std::time::Instant::now() + limit;
        // Poison is recovered; a pipeline worker's panic must not strand
        // every later submission.
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                self.gave_up.store(true, Ordering::Release);
                let n = GAVE_UP.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 4 || n.is_power_of_two() {
                    tracing::info!(
                        gave_up = n,
                        limit_ms = limit.as_millis() as u64,
                        "a submission stopped waiting for a pipeline compile: its draws are dropped until it lands"
                    );
                }
                return;
            }
            done = self.finished.wait_timeout(done, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// Completes a started compile on both normal return and unwind. The
    /// worker catches the panic after this guard has released the waiters.
    pub(super) fn completion(self: &Arc<Self>) -> Complete {
        Complete(Arc::clone(self))
    }
}

/// Drop guard that releases [`Slot::wait`] callers when a compile finishes or unwinds.
pub(super) struct Complete(Arc<Slot>);

impl Drop for Complete {
    fn drop(&mut self) {
        let mut done = self.0.done.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        self.0.finished.notify_all();
    }
}

/// Submission-time waits that gave up on a compile ([`Slot::wait`]).
pub(crate) static GAVE_UP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How long one submission waits for a started compile:
/// `VICTORY_SUBMIT_PIPELINE_WAIT_MS` (default 20, `0` = never wait).
fn wait_limit() -> std::time::Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    let ms = *MS.get_or_init(|| {
        std::env::var("VICTORY_SUBMIT_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(20)
    });
    std::time::Duration::from_millis(ms)
}

/// `made`'s pipeline, with its optimised relink started on a worker when it
/// was linked from libraries and relinks are on.
pub(super) fn settle(slot: &Arc<Slot>, topology: u32, made: Option<Built>) -> Option<Arc<Pipeline>> {
    let (pipeline, linked) = made?;
    if let Some(mut linked) = linked.filter(|_| super::super::linked::relinks()) {
        let slot = Arc::clone(slot);
        super::super::async_make::submit_to(super::super::async_make::Lane::Background, Box::new(move || {
            let Some(queue) = crate::record::shared() else { return };
            let device = queue.device();
            let Some(layout) = layout_with_sets(device, &[]) else { return };
            match linked.optimized(device, layout) {
                Ok(better) => {
                    crate::frame_dump::register_pipeline(
                        victory_vulkan::stream::handles::pipeline_raw(better.handle()),
                        topology,
                        "state=dynamic link=optimized".to_owned(),
                        std::mem::take(&mut linked.stages),
                    );
                    let _ = slot.better.set(Arc::new(better));
                    super::super::vk_cache::save_soon();
                    super::super::counters::publish();
                }
                Err(e) => tracing::warn!(%e, "an optimised relink was refused; the fast link stays"),
            }
        }));
    }
    Some(pipeline)
}

/// What [`make`] made: the pipeline, and the parts it was linked from when it was.
pub(super) type Built = (Arc<Pipeline>, Option<super::super::linked::Linked>);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unstarted_slot_never_waits() {
        let _serial = crate::test_serial::lock();
        Slot::default().wait();
    }

    /// A compile that never finishes costs one submission the limit, and
    /// later ones nothing: the title's thread is never parked behind it.
    #[test]
    fn a_slow_compile_is_waited_for_once_and_boundedly() {
        let _serial = crate::test_serial::lock();
        let slot = Slot::default();
        slot.started.store(true, Ordering::Release);
        let first = std::time::Instant::now();
        slot.wait();
        let took = first.elapsed();
        assert!(took >= wait_limit(), "waited {took:?}");
        assert!(took < wait_limit() + std::time::Duration::from_secs(2), "waited {took:?}");
        let again = std::time::Instant::now();
        slot.wait();
        assert!(again.elapsed() < std::time::Duration::from_millis(5), "a given-up slot is not waited for");
    }

    #[test]
    fn completion_releases_a_waiter_even_when_the_build_unwinds() {
        let _serial = crate::test_serial::lock();
        let slot = Arc::new(Slot::default());
        slot.started.store(true, Ordering::Release);
        let waiting = Arc::clone(&slot);
        let waiter = std::thread::spawn(move || waiting.wait());
        std::thread::yield_now();
        let worker_slot = Arc::clone(&slot);
        let worker = std::thread::spawn(move || {
            let _complete = worker_slot.completion();
            panic!("synthetic pipeline build panic");
        });
        assert!(worker.join().is_err());
        waiter.join().expect("panic completion releases the submission");
    }
}

/// A pipeline that was made: counted, timed, registered for the frame dump.
pub(super) fn made_ok(
    pipeline: Pipeline,
    topology: u32,
    dump_stages: Vec<(String, String, Vec<u8>)>,
    shaders: &[Arc<Shader>],
    spirv_bytes: usize,
    began: std::time::Instant,
) -> Arc<Pipeline> {
    let us = began.elapsed().as_micros() as u64;
    MADE_US[0].fetch_add(us, Ordering::Relaxed);
    MADE_US[1].fetch_max(us, Ordering::Relaxed);
    super::super::vk_cache::save_soon();
    crate::frame_dump::register_pipeline(
        victory_vulkan::stream::handles::pipeline_raw(pipeline.handle()),
        topology,
        "state=dynamic".to_owned(),
        dump_stages,
    );
    if let Some(queue) = crate::record::shared() {
        let label: Vec<String> = shaders.iter().map(|s| crate::pipeline::compute::labelled(s)).collect();
        victory_vulkan::shader_stats::log(queue.device(), pipeline.handle(), &label.join("+"));
    }
    let n = COUNTS[0].fetch_add(1, Ordering::Relaxed) + 1;
    let ms = us as f64 / 1e3;
    if ms > 500.0 {
        let named: Vec<String> = shaders
            .iter()
            .map(|s| {
                let hash = s.hash();
                match victory_shaders::names::name_of(hash) {
                    Some(name) => format!("{}:{hash}({name})", s.stage),
                    None => format!("{}:{hash}", s.stage),
                }
            })
            .collect();
        tracing::warn!(
            pipelines = n,
            shaders = ?named,
            spirv_bytes,
            ms,
            "slow graphics pipeline compile (> 500 ms)"
        );
    } else if n <= 8 || n.is_power_of_two() {
        tracing::info!(
            pipelines = n,
            stages = ?shaders,
            spirv_bytes,
            ms,
            "a title pipeline is now a Vulkan pipeline"
        );
    }
    Arc::new(pipeline)
}

/// Graphics slots whose compile was started and that hold no pipeline yet:
/// `(running, finished without a pipeline)` -- the second must stay 0 (a job
/// that completed its guard without `cell.set`), the first is work in flight.
pub(crate) fn stranded() -> (usize, usize) {
    let Some(map) = super::MADE.get() else { return (0, 0) };
    let slots: Vec<Arc<Slot>> = map.lock().values().cloned().collect();
    let open = slots.iter().filter(|s| s.started.load(Ordering::Acquire) && s.cell.get().is_none());
    open.fold((0, 0), |(run, fin), s| {
        if *s.done.lock().unwrap_or_else(|e| e.into_inner()) { (run, fin + 1) } else { (run + 1, fin) }
    })
}

/// `VICTORY_SYNC_ONLY=<hash>[,...]` (off by default): a bind of a pipeline that holds one of
/// these programs waits up to 10 s for its compile (`bind_in_inner`), so a probed program
/// (`VICTORY_FRAGMENT_PROBE`, whose module is never cached) is in the frame a capture takes.
/// Every other pipeline stays asynchronous: a global `VICTORY_ASYNC_PIPELINES=0` on a cold
/// cache keeps the title's thread past its 30 s watchdog.
pub(crate) fn sync_only(shaders: &[Arc<Shader>]) -> Option<std::time::Duration> {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        std::env::var("VICTORY_SYNC_ONLY")
            .map(|v| v.split(',').map(|h| h.trim().to_owned()).filter(|h| !h.is_empty()).collect())
            .unwrap_or_default()
    });
    (!list.is_empty() && shaders.iter().any(|s| list.iter().any(|h| s.hash().starts_with(h.as_str()))))
        .then(|| std::time::Duration::from_secs(10))
}
