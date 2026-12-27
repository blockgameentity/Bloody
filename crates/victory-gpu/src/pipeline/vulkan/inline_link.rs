//! A first bind whose parts are made links its pipeline itself, while a link takes under a millisecond.
//!
//! w405, w406: ~800 first binds found both shader parts in memory and still queued for a worker; the work was 1-2 ms (p50), the queue up to 190 ms
//! (60 weathering pipelines asked for in one frame), and the draws went without a pipeline or a submission waited. The link is the whole of the work.
//!
//! The rules: only a link ([`linked::parts_ready`]), never an import or a compile (an import is two parts of 1.08 ms each on average in w406, so it is over
//! the millisecond and stays with the workers and the boot prefetch); not while the driver refuses builds (`driver_gate`); only while links measure
//! under [`LIMIT`] (a moving mean over these and the workers' links); and at most `VICTORY_BIND_INLINE_MS` (default 8, `0` = off) of them a frame, all
//! threads together. A link that fails is left to the worker, with its retries.
//!
//! Counters `bind_inline.{linked,us,longest_us,over_limit,over_frame,failed}`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::*;
use crate::pipeline::{driver_gate, driver_retry, linked, store_prefetch, topology};

const LIMIT: Duration = Duration::from_millis(1);
const DEFAULT_MS: u64 = 8;

#[derive(Default)]
struct Budget {
    frame: u64,
    spent: Duration,
    /// The moving mean of a link; zero until one was measured.
    mean: Duration,
}

#[derive(Debug, PartialEq, Eq)]
enum Answer {
    Link,
    /// Links are slower than [`LIMIT`] now.
    Slow,
    /// The frame's time is used up.
    Spent,
}

impl Budget {
    fn ask(&mut self, frame: u64, most: Duration) -> Answer {
        if self.frame != frame {
            (self.frame, self.spent) = (frame, Duration::ZERO);
        }
        if self.mean >= LIMIT {
            Answer::Slow
        } else if self.spent + self.mean >= most {
            Answer::Spent
        } else {
            Answer::Link
        }
    }

    fn measured(&mut self, took: Duration) {
        self.mean = if self.mean.is_zero() { took } else { (self.mean * 7 + took) / 8 };
    }
}

static BUDGET: Mutex<Budget> = Mutex::new(Budget { frame: 0, spent: Duration::ZERO, mean: Duration::ZERO });
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const NAMES: [&str; 6] = ["linked", "us", "longest_us", "over_limit", "over_frame", "failed"];

fn parse(raw: Option<&str>) -> Duration {
    Duration::from_millis(raw.and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_MS))
}

fn most() -> Duration {
    static MS: OnceLock<Duration> = OnceLock::new();
    *MS.get_or_init(|| {
        crate::counters::register_provider(|out| {
            for (name, v) in NAMES.iter().zip(&COUNTS) {
                out.push((format!("bind_inline.{name}"), v.load(Relaxed)));
            }
        });
        parse(std::env::var("VICTORY_BIND_INLINE_MS").ok().as_deref())
    })
}

/// A worker's link took `took`: what the next bind would pay.
pub(super) fn measured(took: Duration) {
    BUDGET.lock().measured(took);
}

/// Links the pipeline of a slot the caller has begun, on this thread. `None`: nothing was done, a worker makes it.
pub(super) fn link(
    slot: &Made,
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
    elements: &[(u32, u32, u32)],
    dual: bool,
) -> Option<Command> {
    let most = most();
    if most.is_zero()
        || !store_prefetch::prelink_enabled()
        || !linked::enabled()
        || !linked::parts_ready(shaders, &topology::of(topology), elements, dual)
        || driver_gate::storming()
    {
        return None;
    }
    match BUDGET.lock().ask(crate::frame::current(), most) {
        Answer::Link => {}
        Answer::Slow => {
            COUNTS[3].fetch_add(1, Relaxed);
            return None;
        }
        Answer::Spent => {
            COUNTS[4].fetch_add(1, Relaxed);
            return None;
        }
    }
    let device = crate::record::shared_if_open()?.device();
    let layout = layout_with_sets(device, shaders)?;
    let began = Instant::now();
    let (made, _) = driver_retry::scoped(|| linked::make(device, layout, shaders, color, depth, &topology::of(topology), elements, dual));
    let took = began.elapsed();
    {
        let mut budget = BUDGET.lock();
        budget.measured(took);
        budget.spent += took;
    }
    let us = took.as_micros() as u64;
    COUNTS[1].fetch_add(us, Relaxed);
    COUNTS[2].fetch_max(us, Relaxed);
    let Some((pipeline, parts)) = made else {
        COUNTS[5].fetch_add(1, Relaxed);
        return None;
    };
    COUNTS[0].fetch_add(1, Relaxed);
    let _complete = slot.completion();
    let store_backed = parts.store_backed;
    let pipeline = made_ok(pipeline, topology, parts.stages.clone(), shaders, 0, began);
    let (made, store_backed) = settle(slot, topology, Some((pipeline, Some(parts), store_backed)));
    slot.set_result(made, store_backed);
    crate::pipeline::waits::finished(crate::pipeline::waits::id_of(slot), true);
    prelink::publish_soon();
    slot.bind_command()
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn us(n: u64) -> Duration {
        Duration::from_micros(n)
    }

    #[test]
    fn the_switch_is_eight_milliseconds_a_frame() {
        assert_eq!(parse(None), Duration::from_millis(8));
        assert_eq!(parse(Some(" 0 ")), Duration::ZERO);
        assert_eq!(parse(Some("junk")), Duration::from_millis(8));
    }

    #[test]
    fn a_frame_links_until_its_time_is_used_up() {
        let mut b = Budget::default();
        assert_eq!(b.ask(5, us(8000)), Answer::Link, "nothing measured yet");
        b.measured(us(400));
        b.spent = us(7500);
        assert_eq!(b.ask(5, us(8000)), Answer::Link);
        b.spent = us(7700);
        assert_eq!(b.ask(5, us(8000)), Answer::Spent, "the next one would end past it");
        assert_eq!(b.ask(6, us(8000)), Answer::Link, "the next frame has its own");
    }

    #[test]
    fn links_over_a_millisecond_go_to_the_workers_until_they_are_fast_again() {
        let mut b = Budget::default();
        b.measured(us(3000));
        assert_eq!(b.ask(1, us(8000)), Answer::Slow);
        for _ in 0..12 {
            b.measured(us(200));
        }
        assert_eq!(b.ask(1, us(8000)), Answer::Link, "the workers' links are measured too");
    }

    #[test]
    fn parts_that_are_not_made_leave_the_slot_to_the_worker() {
        let _serial = crate::test_serial::lock();
        let slot = Made::default();
        assert!(slot.begin());
        let pair = [
            crate::pipeline::test_shader_with_hash("vertex", "abababababababab"),
            crate::pipeline::test_shader_with_hash("pixel", "cdcdcdcdcdcdcdcd"),
        ];
        assert!(link(&slot, &pair, &[97], None, 4, &[], false).is_none());
        assert!(slot.is_empty());
    }
}
