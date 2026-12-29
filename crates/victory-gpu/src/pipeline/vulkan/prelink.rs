//! Optional fast links of successfully imported graphics libraries.
use super::*;
use crate::pipeline::{
    async_make, driver_gate, driver_retry, dual_source, linked, store_prefetch, topology,
    vertex_layout,
};

enum Source {
    Libraries(linked::Linked),
    Whole(whole::Stages),
}

pub(super) struct Ready {
    pipeline: Pipeline,
    source: Source,
    elapsed: std::time::Duration,
    inputs: Option<Arc<[(u32, u8)]>>,
    store_backed: bool,
    created_frame: u64,
    created_ms: u64,
    /// The last loads bound it: it waits for its first bind however long that takes (`recent_book`).
    keep: bool,
}

#[inline]
fn is_ready_cold(
    keep: bool,
    store_backed: bool,
    created_frame: u64,
    created_ms: u64,
    policy: crate::pipeline::cold_evict::Policy,
) -> bool {
    !keep && store_backed && policy.is_cold_for(created_frame, created_ms, false)
}

/// Removes a cold never-bound prelinked pipeline from `slot.ready` so driver
/// host memory is reclaimed even if the title never binds the pipeline.
pub(super) fn take_if_cold(
    slot: &Slot,
    policy: crate::pipeline::cold_evict::Policy,
) -> Option<Arc<Pipeline>> {
    let mut ready = slot.ready.try_lock()?;
    let entry = ready.as_deref()?;
    if !is_ready_cold(entry.keep, entry.store_backed, entry.created_frame, entry.created_ms, policy) {
        return None;
    }
    let taken = ready.take()?;
    Some(Arc::new(taken.pipeline))
}

/// Whether `slot` holds a pipeline that is kept for its first bind.
pub(super) fn is_kept(slot: &Slot) -> bool {
    slot.ready.try_lock().is_some_and(|r| r.as_deref().is_some_and(|r| r.keep))
}

// Only the first real bind publishes diagnostics and schedules an optimized relink.
pub(super) fn consume(slot: &Made, topology: u32, shaders: &[Arc<Shader>]) -> Option<Command> {
    let Ready {
        pipeline,
        source,
        elapsed,
        inputs,
        store_backed,
        ..
    } = *slot.ready.lock().take()?;
    // Archive-backed shaders and the book's owned containers can be separate objects.
    if let Some(inputs) = inputs
        && let Some(vs) = shaders.iter().find(|s| s.stage == "vertex")
    {
        vs.set_inputs(&inputs);
    }
    let _complete = slot.completion();
    let began = std::time::Instant::now() - elapsed;
    let (stages, parts) = match source {
        Source::Libraries(parts) => (parts.stages.clone(), Some(parts)),
        Source::Whole(stages) => (stages, None),
    };
    let pipeline = made_ok(pipeline, topology, stages, shaders, 0, began);
    let (made, store_backed) = settle(slot, topology, Some((pipeline, parts, store_backed)));
    slot.set_result(made, store_backed);
    crate::pipeline::waits::finished(crate::pipeline::waits::id_of(slot), true);
    store_prefetch::REUSED.fetch_add(1, Ordering::Relaxed);
    publish_soon();
    slot.bind_command()
}

/// Publishes the pipeline counters from a worker: file I/O stays off the recording thread, bursts of first binds are one.
pub(super) fn publish_soon() {
    static PUBLISH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !PUBLISH.swap(true, Ordering::AcqRel) {
        async_make::submit_to(async_make::Lane::Background, Box::new(|| {
            PUBLISH.store(false, Ordering::Release);
            crate::pipeline::counters::publish();
        }));
    }
}

fn single_stage(shaders: &[Arc<Shader>], dual: bool) -> bool {
    matches!(shaders, [s] if matches!(s.stage, "mesh" | "vertex")) && !dual
}

fn slot_already_claimed(key: u128) -> bool {
    let Some(map) = MADE.get() else {
        return false;
    };
    let Some(slot) = map.lock().get(&key).cloned() else {
        return false;
    };
    slot.started.load(Ordering::Acquire) || slot.ready.lock().is_some()
}

/// Makes the linked parts of one graphics pipeline now, on the calling thread, and keeps them
/// in the run's part maps with optional fast linking (`super::store_prefetch`). `true` when
/// every part exists.
pub(in crate::pipeline) fn prefetch(
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
    elements: &[(u32, u32, u32)],
    dual: bool,
    keep: bool,
) -> bool {
    let Some(queue) = crate::record::shared_if_open() else {
        return false;
    };
    // Ensure any driver background thread cloned inside Vulkan pipeline/binary calls
    // does not inherit `store-pf-*` or `store-prefetch`.
    let _name = crate::pipeline::thread_name::ScopedThreadName::enter(c"vk-drv-pf");
    let device = queue.device();
    if !linked::enabled() {
        return false;
    }
    let fallback = victory_shader::emit::mesh_fallback();
    let mesh_enabled = fallback
        || (device.extensions.mesh_shader
            && !std::env::var_os("VICTORY_MESH_SHADERS").is_some_and(|v| v == "0"));
    if unsupported_graphics_stage(shaders, mesh_enabled).is_some() {
        return false;
    }
    if dual && !dual_source::supported() {
        return false;
    }
    let single = single_stage(shaders, dual);
    let prelink = store_prefetch::prelink_enabled();
    if single && !prelink {
        return false;
    }
    let load_fast = victory_pipeline::load_fast_enabled();
    let ints = vertex_layout::integer_inputs(elements);
    let precomputed_key = if load_fast && prelink {
        let key = graphics_key(shaders, color, depth, topology, ints, elements.len(), dual);
        if slot_already_claimed(key) {
            return true;
        }
        Some(key)
    } else {
        None
    };
    let Some(layout) = layout_with_sets(device, shaders) else {
        return false;
    };
    let shape = topology::of(topology);
    let gathered = if !single {
        if load_fast {
            let Some(parts) = linked::prefetch_parts(
                device, layout, shaders, color, depth, &shape, elements, dual,
            ) else {
                return false;
            };
            Some(parts)
        } else {
            if !linked::prefetch(
                device, layout, shaders, color, depth, &shape, elements, dual,
            ) {
                return false;
            }
            None
        }
    } else {
        None
    };
    if !prelink {
        return true;
    }
    let key = precomputed_key
        .unwrap_or_else(|| graphics_key(shaders, color, depth, topology, ints, elements.len(), dual));
    let slot = MADE
        .get_or_init(|| Mutex::new(HashMap::default()))
        .lock()
        .entry(key)
        .or_default()
        .clone();
    if slot.started.load(Ordering::Acquire) || slot.ready.lock().is_some() {
        return true;
    }
    // A racing bind can proceed normally. Never claim the slot or publish a refusal.
    let gate = driver_gate::enter(true);
    let began = std::time::Instant::now();
    let (result, _) = driver_retry::scoped(|| {
        if single {
            victory_vulkan::pipeline_binary::store_only(|| {
                let (pipeline, stages, _, store_backed) = whole::build(
                    device, layout, shaders, color, depth, topology, elements, dual, true,
                )?;
                Some((pipeline, Source::Whole(stages), store_backed))
            })
        } else if let Some(parts) = gathered {
            // Single-pass fast path: link directly from the already-gathered parts
            // instead of running `linked::gather` a second time.
            linked::link_gathered(device, layout, shaders, parts).map(|(pipeline, parts)| {
                let store_backed = parts.store_backed;
                (pipeline, Source::Libraries(parts), store_backed)
            })
        } else {
            linked::make(
                device, layout, shaders, color, depth, &shape, elements, dual,
            )
            .map(|(pipeline, parts)| {
                let store_backed = parts.store_backed;
                (pipeline, Source::Libraries(parts), store_backed)
            })
        }
    });
    drop(gate);
    if single && result.is_none() {
        // A later library lookup must not inherit this thread's monolithic miss.
        let _ = victory_vulkan::pipeline_binary::take_store_miss();
        return false;
    }
    if let Some((pipeline, parts, store_backed)) = result {
        let mut ready = slot.ready.lock();
        if !slot.started.load(Ordering::Acquire) && ready.is_none() {
            let inputs = shaders
                .iter()
                .find(|s| s.stage == "vertex")
                .map(|s| s.inputs());
            *ready = Some(Box::new(Ready {
                pipeline,
                source: parts,
                elapsed: began.elapsed(),
                inputs,
                store_backed,
                created_frame: crate::frame::current(),
                created_ms: crate::pipeline::cold_evict::now_ms(),
                keep,
            }));
            store_prefetch::PRELINKED.fetch_add(1, Ordering::Relaxed);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn book_key_matches_live_integer_layout_and_separates_variants() {
        let _serial = crate::test_serial::lock();
        let elements = [(6, 0, 0), (30, 12, 0)];
        let draw = State {
            elements: elements.into(),
            int_inputs: 2,
            ..State::default()
        };
        let ints = vertex_layout::integer_inputs(&elements);
        let live = key_with_vertex(&[], &[97], Some(126), 17, &draw);
        let book = |count, dual| graphics_key(&[], &[97], Some(126), 17, ints, count, dual);
        assert_eq!(live, book(elements.len(), false));
        assert_ne!(live, book(elements.len(), true));
        assert_ne!(live, book(elements.len() + 1, false));
    }

    #[test]
    fn only_a_single_pre_raster_stage_imports_whole() {
        let vs = crate::pipeline::shader("vertex", b"depth-only-vs");
        let ms = crate::pipeline::shader("mesh", b"depth-only-ms");
        let ps = crate::pipeline::shader("pixel", b"depth-only-ps");
        assert!(single_stage(std::slice::from_ref(&vs), false));
        assert!(single_stage(std::slice::from_ref(&ms), false));
        assert!(!single_stage(std::slice::from_ref(&ps), false));
        assert!(!single_stage(&[ms], true));
        assert!(!single_stage(&[vs, ps], false));
    }

    #[test]
    fn absent_prelink_leaves_the_claimed_slot_for_the_worker() {
        let slot = Made::default();
        assert!(slot.begin());
        assert!(consume(&slot, 4, &[]).is_none());
        assert!(slot.is_empty());
        assert!(!slot.begin());
    }

    #[test]
    fn ready_eviction_requires_store_backed_and_never_bound_policy() {
        let policy = crate::pipeline::cold_evict::Policy::build(1000, 600, 60_000, true, 40_000, 30_000, 500, 20_000);
        // Never-bound uses 150 frames / 10_000 ms in steady state.
        assert!(!is_ready_cold(false, false, 800, 40_000, policy), "non-store-backed is never evicted");
        assert!(!is_ready_cold(false, true, 900, 40_000, policy), "too few frames");
        assert!(!is_ready_cold(false, true, 800, 55_000, policy), "too little wall time");
        assert!(is_ready_cold(false, true, 800, 40_000, policy), "store-backed never-bound evicts aggressively");
        assert!(!is_ready_cold(true, true, 800, 40_000, policy), "what the last loads bound waits for its scene");
    }

    #[test]
    fn slot_already_claimed_detects_missing_started_and_ready_slots() {
        let _serial = crate::test_serial::lock();
        let key = graphics_key(&[], &[99], Some(126), 17, 0, 0, false);
        assert!(!slot_already_claimed(key), "absent key is unclaimed");

        let started_slot = Made::default();
        assert!(started_slot.begin());
        MADE.get_or_init(|| Mutex::new(HashMap::default()))
            .lock()
            .insert(key, started_slot);
        assert!(slot_already_claimed(key), "started slot skips prefetch gather");
        MADE.get().unwrap().lock().remove(&key);
    }
}
