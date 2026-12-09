//! Group commit for GPU detiles: threads that arrive while another thread is
//! recording hand over their textures and wait, so one command buffer and one
//! `vkQueueSubmit` carry every texture that queued meanwhile. A call still
//! returns only once its texture's work has been submitted (the image is
//! ordered before any later submission on the queue), so callers keep the
//! contract of the one-texture-per-submit version.

use std::collections::HashMap;

use ash::vk;
use parking_lot::{Condvar, Mutex, MutexGuard};

use super::{DetileDispatch, DetileShaders, DetileRunner, InFlight, RUNNER, get_or_init};
use crate::device::Device;
use crate::image::ImageView;
use crate::submit2::{self, Sem};

/// Most textures in one command buffer (`VICTORY_DETILE_BATCH`, default 64;
/// 1 = one submission per texture, the old behaviour).
fn max_items() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_DETILE_BATCH").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| n >= 1).unwrap_or(64)
    })
}
const MAX_DISPATCHES: usize = 1024;

/// One texture's work, views already made.
pub(super) struct Item {
    pub image: vk::Image,
    pub whole: vk::ImageSubresourceRange,
    pub view_format: vk::Format,
    pub dispatches: Vec<DetileDispatch>,
    pub page_bdas: Vec<u64>,
    pub views: Vec<ImageView>,
    pub keep_alive: Option<Box<dyn Send>>,
}

#[derive(Default)]
struct State {
    pending: Vec<(u64, Item)>,
    next: u64,
    flushing: bool,
    results: HashMap<u64, Result<(), String>>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static DONE: Condvar = Condvar::new();

/// Queues `item` and returns when the batch that carried it was submitted.
pub(super) fn submit(device: &Device, shaders: DetileShaders<'_>, item: Item) -> Result<(), String> {
    let mut guard = STATE.lock();
    let st = guard.get_or_insert_with(State::default);
    let ticket = st.next;
    st.next += 1;
    st.pending.push((ticket, item));
    loop {
        let st = guard.as_mut().expect("state");
        if let Some(r) = st.results.remove(&ticket) {
            return r;
        }
        if st.flushing {
            DONE.wait(&mut guard);
            continue;
        }
        st.flushing = true;
        let batch = std::mem::take(&mut st.pending);
        let tickets: Vec<u64> = batch.iter().map(|(t, _)| *t).collect();
        let items: Vec<Item> = batch.into_iter().map(|(_, i)| i).collect();
        let outcome = MutexGuard::unlocked(&mut guard, || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| flush(device, shaders, items)))
        });
        let st = guard.as_mut().expect("state");
        let results = outcome.unwrap_or_else(|_| {
            tickets.iter().map(|_| Err("detile batch panicked".to_owned())).collect()
        });
        for (t, r) in tickets.into_iter().zip(results) {
            st.results.insert(t, r);
        }
        st.flushing = false;
        DONE.notify_all();
    }
}

fn flush(device: &Device, shaders: DetileShaders<'_>, items: Vec<Item>) -> Vec<Result<(), String>> {
    let n = items.len();
    let mut guard = RUNNER.lock();
    let runner = match get_or_init(&mut guard, device, shaders) {
        Ok(r) => r,
        Err(e) => return (0..n).map(|_| Err(e.clone())).collect(),
    };
    // Finished work is only reclaimed when it piles up (a timeline query per
    // call was a cost of its own).
    if runner.in_flight.len() >= 4 || runner.free_cbs.is_empty() {
        runner.reclaim();
    }
    let mut results: Vec<Result<(), String>> = (0..n).map(|_| Ok(())).collect();
    let mut rest = items.into_iter().enumerate().peekable();
    while rest.peek().is_some() {
        let mut chunk: Vec<(Item, Option<(u64, u64)>)> = Vec::new();
        let mut at: Vec<usize> = Vec::new();
        let mut dispatches = 0;
        let mut has_pages = false;
        while let Some((idx, it)) = rest.peek() {
            let idx = *idx;
            if chunk.len() >= max_items()
                || (!chunk.is_empty() && dispatches + it.dispatches.len() > MAX_DISPATCHES)
            {
                break;
            }
            let slot = if it.page_bdas.is_empty() {
                None
            } else {
                let bytes = std::mem::size_of_val(it.page_bdas.as_slice()) as u64;
                if bytes > super::PAGE_RING_BYTES {
                    let _ = rest.next();
                    results[idx] = Err("P5(b) scattered page table exceeds ring capacity".to_owned());
                    continue;
                }
                match runner.page_ring.alloc(bytes, 8) {
                    Some(s) => Some((s.id, s.offset)),
                    None if has_pages => break,
                    None => {
                        // The chunk is empty, so every slot is sealed.
                        let Some(oldest) = runner.page_ring.oldest_value() else {
                            let _ = rest.next();
                            results[idx] = Err("P5(b) scattered page table ring exhausted".to_owned());
                            continue;
                        };
                        if let Err(e) = runner.timeline.wait(oldest) {
                            let _ = rest.next();
                            results[idx] = Err(e);
                            continue;
                        }
                        runner.reclaim();
                        continue;
                    }
                }
            };
            has_pages |= slot.is_some();
            let (_, it) = rest.next().expect("peeked");
            dispatches += it.dispatches.len();
            at.push(idx);
            chunk.push((it, slot));
        }
        if chunk.is_empty() {
            continue;
        }
        if let Err(e) = record_and_submit(device, runner, chunk) {
            for i in at {
                results[i] = Err(e.clone());
            }
        }
    }
    results
}

fn record_and_submit(
    device: &Device,
    runner: &mut DetileRunner,
    chunk: Vec<(Item, Option<(u64, u64)>)>,
) -> Result<(), String> {
    let total: usize = chunk.iter().map(|(i, _)| i.dispatches.len()).sum();
    if !runner.push {
        while runner.in_flight_sets + total > (super::MAX_DESC_SETS as usize - 64) {
            let Some(oldest) = runner.in_flight.first().map(|f| f.value) else {
                return Err("P5(b) detile batch exceeds descriptor pool".to_owned());
            };
            runner.timeline.wait(oldest)?;
            runner.reclaim();
        }
    }
    let seal_all = |runner: &mut DetileRunner, value: u64| {
        for (_, slot) in &chunk {
            if let Some((id, _)) = slot {
                runner.page_ring.seal(*id, value);
            }
        }
    };
    let cb = match runner.acquire_cb() {
        Ok(cb) => cb,
        Err(e) => {
            seal_all(runner, 0);
            return Err(e);
        }
    };
    let mut sets: Vec<vk::DescriptorSet> = Vec::new();
    let recorded = (|| -> Result<(), String> {
        let dev = &runner.device;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cb` is idle and exclusively ours under `RUNNER`.
        unsafe { dev.begin_command_buffer(cb, &begin) }
            .map_err(|e| format!("vkBeginCommandBuffer (detile): {e}"))?;
        let to_general: Vec<_> = chunk
            .iter()
            .map(|(i, _)| {
                vk::ImageMemoryBarrier2::default()
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(i.image)
                    .subresource_range(i.whole)
            })
            .collect();
        let dep_in = vk::DependencyInfo::default().image_memory_barriers(&to_general);
        // SAFETY: `cb` is recording; every image is live (callers hold them).
        unsafe { dev.cmd_pipeline_barrier2(cb, &dep_in) };

        if !runner.push {
            // One allocation and one update for every dispatch of the batch.
            let layouts = vec![runner.set_layout; total];
            let alloc = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(runner.desc_pool)
                .set_layouts(&layouts);
            // SAFETY: `desc_pool` is locked by `RUNNER` and has headroom.
            sets = unsafe { dev.allocate_descriptor_sets(&alloc) }
                .map_err(|e| format!("vkAllocateDescriptorSets (detile): {e}"))?;
            let infos: Vec<[vk::DescriptorImageInfo; 1]> = chunk
                .iter()
                .flat_map(|(i, _)| i.views.iter())
                .map(|v| {
                    [vk::DescriptorImageInfo::default()
                        .image_view(v.handle())
                        .image_layout(vk::ImageLayout::GENERAL)]
                })
                .collect();
            let writes: Vec<vk::WriteDescriptorSet> = sets
                .iter()
                .zip(&infos)
                .map(|(set, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(*set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(info)
                })
                .collect();
            // SAFETY: sets and views are live; `infos` outlives the call.
            unsafe { dev.update_descriptor_sets(&writes, &[]) };
        }

        let mut bound = vk::Format::UNDEFINED;
        let mut n = 0;
        for (item, slot) in &chunk {
            if bound != item.view_format {
                let pipe = runner.pipe_for(item.view_format)?;
                // SAFETY: `cb` is recording; the pipeline is ours.
                unsafe { dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe) };
                bound = item.view_format;
            }
            for (d, view) in item.dispatches.iter().zip(&item.views) {
                let mut push = d.push_bytes;
                if let Some((_, off)) = slot {
                    push[..8].copy_from_slice(&(runner.page.bda + off).to_ne_bytes());
                }
                // SAFETY: `cb` is recording; views are kept in `InFlight`
                // until the GPU passes this submission.
                unsafe {
                    if runner.push {
                        let info = [vk::DescriptorImageInfo::default()
                            .image_view(view.handle())
                            .image_layout(vk::ImageLayout::GENERAL)];
                        let write = [vk::WriteDescriptorSet::default()
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(&info)];
                        dev.cmd_push_descriptor_set(
                            cb,
                            vk::PipelineBindPoint::COMPUTE,
                            runner.pipe_layout,
                            0,
                            &write,
                        );
                    } else {
                        dev.cmd_bind_descriptor_sets(
                            cb,
                            vk::PipelineBindPoint::COMPUTE,
                            runner.pipe_layout,
                            0,
                            &[sets[n]],
                            &[],
                        );
                    }
                    dev.cmd_push_constants(
                        cb,
                        runner.pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        &push,
                    );
                    dev.cmd_dispatch(cb, d.width_blocks.div_ceil(8), d.height_blocks.div_ceil(8), 1);
                }
                n += 1;
            }
        }
        let to_sampled: Vec<_> = chunk
            .iter()
            .map(|(i, _)| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(
                        vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
                    )
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(i.image)
                    .subresource_range(i.whole)
            })
            .collect();
        let dep_out = vk::DependencyInfo::default().image_memory_barriers(&to_sampled);
        // SAFETY: as above.
        unsafe {
            dev.cmd_pipeline_barrier2(cb, &dep_out);
            dev.end_command_buffer(cb)
                .map_err(|e| format!("vkEndCommandBuffer (detile): {e}"))
        }
    })();

    let fail = |runner: &mut DetileRunner, sets: &[vk::DescriptorSet], e: String| {
        if !sets.is_empty() {
            // SAFETY: never submitted, so the sets are idle.
            let _ = unsafe { runner.device.free_descriptor_sets(runner.desc_pool, sets) };
        }
        seal_all(runner, 0);
        runner.free_cbs.push(cb);
        Err(e)
    };
    if let Err(e) = recorded {
        return fail(runner, &sets, e);
    }
    let value = runner.next + 1;
    let sent = {
        let _queue = device.queue_access();
        submit2::submit(
            device,
            &[cb],
            &[],
            &[Sem::timeline(runner.timeline.handle(), value)],
            vk::Fence::null(),
        )
    };
    if let Err(e) = sent {
        return fail(runner, &sets, e);
    }
    seal_all(runner, value);
    runner.next = value;
    runner.in_flight_sets += sets.len();
    let mut views = Vec::with_capacity(total);
    let mut keep = Vec::new();
    for (item, _) in chunk {
        crate::target_layout::set(item.image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        views.extend(item.views);
        keep.extend(item.keep_alive);
    }
    runner.in_flight.push(InFlight { value, cb, _views: views, sets, _keep_alive: keep });
    Ok(())
}
