//! A made pipeline's bookkeeping: its slot in `super::MADE`, the optimised
//! relink of a linked one, and the counters and frame-dump entry every made
//! pipeline gets.

use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};

use victory_vulkan::pipeline::Pipeline;

use super::super::Shader;
use super::{COUNTS, MADE_US, layout_with_sets};

/// A pipeline's place in [`MADE`]: what it came to, and whether a worker has
/// been started for it (`super::async_make`).
#[derive(Default)]
pub(super) struct Slot {
    pub(super) cell: OnceLock<Option<Arc<Pipeline>>>,
    pub(super) started: std::sync::atomic::AtomicBool,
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
}

/// `made`'s pipeline, with its optimised relink started on a worker when it
/// was linked from libraries and relinks are on.
pub(super) fn settle(slot: &Arc<Slot>, topology: u32, made: Option<Built>) -> Option<Arc<Pipeline>> {
    let (pipeline, linked) = made?;
    if let Some(linked) = linked.filter(|_| super::super::linked::relinks()) {
        let slot = Arc::clone(slot);
        super::super::async_make::submit(Box::new(move || {
            let Some(queue) = crate::record::shared() else { return };
            let device = queue.device();
            let Some(layout) = layout_with_sets(device, &[]) else { return };
            match linked.optimized(device, layout) {
                Ok(better) => {
                    crate::frame_dump::register_pipeline(
                        victory_vulkan::stream::handles::pipeline_raw(better.handle()),
                        topology,
                        "state=dynamic link=optimized".to_owned(),
                        linked.stages.clone(),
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

/// A pipeline that was made: counted, timed, registered for the frame dump.
pub(super) fn made_ok(
    pipeline: Pipeline,
    topology: u32,
    dump_stages: Vec<(String, String, Vec<u8>)>,
    shaders: &[Arc<Shader>],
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
    let n = COUNTS[0].fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        tracing::info!(
            pipelines = n,
            stages = ?shaders,
            ms = began.elapsed().as_secs_f64() * 1e3,
            "a title pipeline is now a Vulkan pipeline"
        );
    }
    Arc::new(pipeline)
}
