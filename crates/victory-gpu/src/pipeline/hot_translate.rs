//! `VICTORY_BG_PRECOMPILE_HOT` (on by default; `=0` disables): the background
//! precompile workers (and the `Lane::Warm` book warmer) translate the
//! containers of bound compute pipelines still queued before they go on with
//! the archive (book).
//!
//! After a translator change every compute pipeline is translated again, and
//! that is CPU work on the compute lanes: `target/loop/dl1` ended with
//! `bigcompute=372` queued after 111 s, its 3 workers at 80-94 % of a core,
//! the driver compiles themselves cache hits (p50 0.37 ms) -- while three
//! `bg-precompile` threads at 89 % translated the archive in file order,
//! speculatively. With this on those threads take wanted containers first,
//! from the end the lanes reach last (the least urgent of the wanted), so the
//! two sides rarely translate the same one and a lane worker that pops a job a
//! helper did finds its translation cached. The helpers stay `SCHED_IDLE`: they
//! use cores nobody else wants, as before, only for work a frame waits on.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

use super::Shader;

fn enabled_from(val: Option<&std::ffi::OsStr>) -> bool {
    val.is_none_or(|v| v != "0")
}

pub(crate) fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = enabled_from(std::env::var_os("VICTORY_BG_PRECOMPILE_HOT").as_deref());
    cell.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

struct Wanted {
    shader: Arc<Shader>,
    priority: usize,
    urgency: Arc<AtomicU64>,
    seq: u64,
}

impl Wanted {
    /// The lanes' order (`async_queue`): smaller goes first there.
    fn score(&self) -> (usize, usize, u64) {
        let urgency = self.urgency.load(Ordering::Relaxed).min(super::async_queue::MAX_URGENCY) as usize;
        (self.priority >> 24, (self.priority & ((1 << 24) - 1)) / (1 + urgency), self.seq)
    }
}

#[derive(Default)]
struct List {
    wanted: Vec<Wanted>,
    seq: u64,
}

impl List {
    fn push(&mut self, shader: Arc<Shader>, priority: usize, urgency: Arc<AtomicU64>) {
        let seq = self.seq;
        self.seq += 1;
        self.wanted.push(Wanted { shader, priority, urgency, seq });
    }

    /// The wanted container the lanes would reach last, the deferred tier
    /// (ray-tracing resolves, ~200 of ~245 cold giants) only when nothing
    /// else is wanted: helpers translate what the picture waits on.
    fn take_last(&mut self) -> Option<Arc<Shader>> {
        let deferred = |w: &Wanted| (w.priority >> 24) >= super::async_queue::DEFERRED_TIER;
        let idx = self
            .wanted
            .iter()
            .enumerate()
            .max_by_key(|(_, w)| (!deferred(w), w.score()))
            .map(|(i, _)| i)?;
        Some(self.wanted.swap_remove(idx).shader)
    }
}

static LIST: Mutex<List> = Mutex::new(List { wanted: Vec::new(), seq: 0 });

/// A bind waits for the compute pipeline of `shader`, queued at `priority`
/// with its blocked-bind counter `urgency`: offer its translation to the helpers.
pub(crate) fn note(shader: &Arc<Shader>, priority: usize, urgency: &Arc<AtomicU64>) {
    if !enabled()
        || super::pc_graphics::is_rt_shader_skipped(std::slice::from_ref(shader))
        || victory_shaders::fast_cache::is_cached(shader.hash())
    {
        return;
    }
    LIST.lock().push(Arc::clone(shader), priority, Arc::clone(urgency));
}

/// Translates one wanted container into the SPIR-V cache, if one is waiting.
/// `false` = nothing wanted (go on with the archive).
pub(crate) fn serve_one() -> bool {
    loop {
        let Some(shader) = LIST.lock().take_last() else { return false };
        if super::pc_graphics::is_rt_shader_skipped(std::slice::from_ref(&shader))
            || victory_shaders::fast_cache::is_cached(shader.hash())
        {
            continue;
        }
        let began = std::time::Instant::now();
        let ok = victory_shaders::fast_cache::precompile_container(shader.container()).is_ok();
        SERVED.fetch_add(1, Ordering::Relaxed);
        let n = SERVED.load(Ordering::Relaxed);
        if n <= 4 || n.is_power_of_two() {
            tracing::info!(served = n, hash = shader.hash(), ok, ms = began.elapsed().as_millis() as u64, "a background precompile worker translated a container a bind waits for");
        }
        return true;
    }
}

static SERVED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;

    fn shader(tag: &str) -> Arc<Shader> {
        Arc::new(Shader {
            unordered: Default::default(),
            stage: "compute",
            hash: OnceLock::new(),
            container: std::borrow::Cow::Owned(tag.as_bytes().to_vec()),
            inputs: OnceLock::new(),
            twin: None,
            module: None,
        })
    }

    #[test]
    fn helpers_take_the_job_the_lanes_reach_last() {
        let _serial = crate::test_serial::lock();
        let mut list = List::default();
        let hot = Arc::new(AtomicU64::new(64));
        let cold = Arc::new(AtomicU64::new(1));
        list.push(shader("critical"), 20_000, Arc::clone(&cold));
        list.push(shader("normal-hot"), (1 << 24) + 60_000, Arc::clone(&hot));
        list.push(shader("normal-cold"), (1 << 24) + 60_000, Arc::clone(&cold));
        list.push(shader("rt"), (64 << 24) + 30_000, Arc::clone(&hot));
        let order: Vec<Vec<u8>> = std::iter::from_fn(|| list.take_last()).map(|s| s.container().to_vec()).collect();
        let order: Vec<&str> = order.iter().map(|b| std::str::from_utf8(b).unwrap()).collect();
        // The reverse of the lanes' order (tier, then size / (1 + urgency)),
        // with the deferred ray-tracing tier last of all.
        assert_eq!(order, ["normal-cold", "normal-hot", "critical", "rt"]);
    }

    #[test]
    fn enabled_by_default_and_disabled_by_zero() {
        use std::ffi::OsStr;
        assert!(enabled_from(None));
        assert!(enabled_from(Some(OsStr::new("1"))));
        assert!(enabled_from(Some(OsStr::new(""))));
        assert!(!enabled_from(Some(OsStr::new("0"))));
    }
}
