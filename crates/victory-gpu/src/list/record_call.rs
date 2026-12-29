use super::{This, record};
use victory_vulkan::stream::Command;

#[path = "record_call_v2.rs"]
pub(crate) mod v2;

/// `Draw(vertices, instances, first, first_instance)`.
pub(super) fn draw(this: This, vertices: u32, instances: u32, first: u32, first_instance: u32) {
    crate::screen::note_draw();
    // A zero-area pass looks like a draw whose shader writes nothing.
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
            tracing::warn!(
                vertices,
                instances,
                first,
                area = ?crate::target::last_pass_area(),
                "a draw is recorded"
            );
        }
    }
    if crate::taint::skip_draw(this as usize) { return; }
    if super::dispatch_lean::fast_v3::enabled() {
        return super::dispatch_lean::fast_v3::draw(this, vertices, instances, first, first_instance);
    }
    super::state::flush_roots(this, false);
    repair_pending_bind(this);
    crate::devmem::on_draw(this as usize);
    crate::placement::on_draw(this as usize);
    if crate::phys::vram_shadow::audit::consumers_active() {
        crate::phys::vram_shadow::audit::on_draw(this as usize, "draw");
    }
    super::note_policy_draw(this);
    record(this, Command::Draw { vertex_count: vertices, instance_count: instances, first_vertex: first, first_instance });
    crate::settled_movie::after_quad(this, vertices, instances);
    crate::skin_alloc::on_draw(this);
    crate::img_dump::after_work(this, false, record);
}

/// `DrawIndexed(indices, instances, first, base, first_instance)`.
pub(super) fn draw_indexed(
    this: This,
    indices: u32,
    instances: u32,
    first: u32,
    base: i32,
    first_instance: u32,
) {
    crate::screen::note_draw();
    if crate::taint::skip_draw(this as usize) { return; }
    if super::dispatch_lean::fast_v3::enabled() {
        return super::dispatch_lean::fast_v3::draw_indexed(this, indices, instances, first, base, first_instance);
    }
    super::state::flush_roots(this, false);
    repair_pending_bind(this);
    crate::devmem::on_draw(this as usize);
    crate::placement::on_draw(this as usize);
    if crate::phys::vram_shadow::audit::consumers_active() {
        crate::phys::vram_shadow::audit::on_draw(this as usize, "draw_indexed");
    }
    super::note_policy_draw(this);
    record(this, Command::DrawIndexed { index_count: indices, instance_count: instances, first_index: first, vertex_offset: base, first_instance });
    crate::settled_movie::after_quad(this, indices, instances);
    crate::skin_alloc::on_draw(this);
    crate::img_dump::after_work(this, false, record);
}

/// `Dispatch(x, y, z)`.
pub(super) fn dispatch(this: This, x: u32, y: u32, z: u32) {
    if super::dispatch_lean::fast_v3::enabled() { return super::dispatch_lean::fast_v3::dispatch(this, x, y, z); }
    if v2::enabled() { return v2::dispatch(this, x, y, z); }
    if crate::compute_hooks::dead(this as usize) { return; }
    // audit, devmem, taint, then the census (it reuses the taint walk, `VICTORY_CENSUS_HANDOFF`), skin alloc: `compute_hooks`.
    crate::compute_hooks::run(this as usize, true);
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_DISPATCH_HOOKS);
    let sets = super::state::flush_roots_cmd(this, true);
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_DISPATCH_ROOTS);
    let hint = crate::dispatch_hint::hint(this as usize, None);
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_DISPATCH_HINT);
    if let Some(mut list) = super::vulkan(this) {
        let stream = list.stream_mut();
        if let Some(sets) = sets { stream.push(sets); }
        if let Some(hint) = hint { stream.push(hint); }
        stream.push(Command::Dispatch { x, y, z });
    }
    crate::ambient_gi::after_dispatch(this, x, y, z);
    crate::img_dump::after_work(this, true, record);
}

/// `DispatchMesh(x, y, z)` / `DispatchMeshX(x, 1, 1)`.
pub(super) fn draw_mesh_tasks(this: This, x: u32, y: u32, z: u32) {
    if crate::taint::skip_draw(this as usize) { return; }
    if super::dispatch_lean::fast_v3::enabled() { return super::dispatch_lean::fast_v3::draw_mesh_tasks(this, x, y, z); }
    super::state::flush_roots(this, false);
    if crate::phys::vram_shadow::audit::consumers_active() {
        crate::phys::vram_shadow::audit::on_draw(this as usize, "draw_mesh");
    }
    if crate::mesh_fallback::enabled() && crate::mesh_fallback::record(this, crate::mesh_fallback::Work::Direct { x, y, z }) {
        return;
    }
    repair_pending_bind(this);
    super::note_policy_draw(this);
    record(this, Command::DrawMeshTasks { x, y, z });
    crate::skin_alloc::on_draw(this);
    crate::img_dump::after_work(this, false, record);
}

/// Pushes a multi-dispatch indirect run under a single `list.vulkan` lock acquisition.
#[allow(clippy::too_many_arguments)]
pub(super) fn push_dispatch_indirect_run(
    this: This,
    sets: Option<Command>,
    buf: u64,
    base_offset: u64,
    address: u64,
    stride: u32,
    max: u32,
) {
    if super::dispatch_lean::fast_v3::enabled() {
        return super::dispatch_lean::fast_v3::push_dispatch_indirect_run(this, sets, buf, base_offset, address, stride, max);
    }
    if v2::enabled() {
        return v2::push_dispatch_indirect_run(this, sets, buf, base_offset, address, stride, max);
    }
    use victory_vulkan::stream::handles::buffer;
    let off_of = |i: u32| u64::from(i) * u64::from(stride);
    // Before the lock: a hint walks the root tables, under locks of its own.
    let hints: smallvec::SmallVec<[Option<Command>; 4]> =
        (0..max).map(|i| crate::dispatch_hint::hint(this as usize, Some(address + off_of(i)))).collect();
    if let Some(mut list) = super::vulkan(this) {
        let stream = list.stream_mut();
        if let Some(sets) = sets {
            stream.push(sets);
        }
        for (i, hint) in (0..max).zip(hints) {
            let off = off_of(i);
            if let Some(hint) = hint {
                stream.push(hint);
            }
            stream.push(Command::DispatchIndirect {
                buffer: buffer(buf),
                offset: base_offset + off,
            });
        }
    }
}

/// `ExecuteIndirect` on Vulkan for single-argument `Draw` (0), `DrawIndexed`
/// (1), `Dispatch` (2 / 105), and `DispatchMesh` (10) signatures.
pub(super) fn execute_indirect(
    this: This,
    kind: u32,
    stride: u32,
    max: u32,
    address: u64,
    counter: Option<u64>,
) -> bool {
    use victory_vulkan::stream::handles::buffer;
    let counted = counter.is_some();
    let (min_bytes, ok) = match kind {
        0 => (16u64, max == 1 || stride == 16),
        1 => (20u64, max == 1 || stride == 20),
        2 | 105 => (12u64, !counted && (max == 1 || (stride >= 12 && stride % 4 == 0))),
        10 => (12u64, max == 1 || stride == 12),
        _ => return false,
    };
    if !ok {
        return false;
    }
    if max == 0 {
        return true;
    }
    let needed = if max == 1 {
        min_bytes
    } else {
        u64::from(max - 1)
            .saturating_mul(u64::from(stride))
            .saturating_add(min_bytes)
    };
    let v3_on = super::dispatch_lean::fast_v3::enabled();
    let v2_on = !v3_on && v2::enabled();
    let mut v3_epoch = None;
    let (args, count_span) = if v3_on {
        if crate::phys::vram_shadow::audit::consumers_active() {
            crate::phys::vram_shadow::audit::on_indirect(this as usize, kind, address, needed, counter);
        }
        let Some((a, c, ep)) = super::dispatch_lean::fast_v3::resolve_spans(address, needed, counter) else {
            super::ei_phase::mark(super::ei_phase::Phase::KeepWhole);
            return false;
        };
        super::ei_phase::mark(super::ei_phase::Phase::KeepWhole);
        v3_epoch = Some(ep);
        (a, c)
    } else if v2_on {
        if crate::phys::vram_shadow::audit::consumers_active() {
            crate::phys::vram_shadow::audit::on_indirect(this as usize, kind, address, needed, counter);
        }
        let Some(pair) = v2::resolve_spans(address, needed, counter) else {
            super::ei_phase::mark(super::ei_phase::Phase::KeepWhole);
            return false;
        };
        super::ei_phase::mark(super::ei_phase::Phase::KeepWhole);
        pair
    } else {
        // Must run even when `!vram_tiles::owns`: `keep_whole` calls `vram_shadow::check_view` first.
        crate::phys::vram_tiles::keep_whole(address, needed);
        if crate::phys::vram_shadow::audit::consumers_active() {
            crate::phys::vram_shadow::audit::on_indirect(this as usize, kind, address, needed, counter);
        }
        super::ei_phase::mark(super::ei_phase::Phase::KeepWhole);
        let Some(args) = crate::resource::device_span_for(address, needed) else {
            return false;
        };
        if args.1 % 4 != 0 || args.2 < needed {
            return false;
        }
        let count_span = match counter {
            Some(addr) => {
                let reused = if super::roots::ei_flush_fast_enabled()
                    && !crate::phys::vram_tiles::coherent::observing()
                {
                    super::roots::reuse_count_span(address, needed, args, addr)
                } else {
                    None
                };
                let span = match reused {
                    Some(s) => s,
                    None => {
                        let Some(span) = crate::resource::device_span_for(addr, 4) else {
                            return false;
                        };
                        if span.1 % 4 != 0 || span.2 < 4 {
                            return false;
                        }
                        span
                    }
                };
                Some(span)
            }
            None => None,
        };
        (args, count_span)
    };
    // A command of a run of dispatches is one record; every other kind names its first record only.
    let records = if matches!(kind, 2 | 105) { max } else { 1 };
    let bytes = if records == 1 { needed } else { min_bytes };
    if let Some(ep) = v3_epoch {
        super::dispatch_lean::fast_v3::note_args_pair((args.0, args.1), address, bytes, u64::from(stride), records, counter.zip(count_span), ep);
    } else {
        crate::phys::vram_shadow::args::note((args.0, args.1), address, bytes, u64::from(stride), records);
        if let (Some(at), Some(span)) = (counter, count_span) {
            crate::phys::vram_shadow::args::note((span.0, span.1), at, 4, 0, 1);
        }
    }
    super::ei_phase::mark(super::ei_phase::Phase::Spans);
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_SPANS);
    match kind {
        0 => {
            let sets = super::state::flush_roots_cmd(this, false);
            super::ei_phase::mark(super::ei_phase::Phase::Flush);
            victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_FLUSH);
            let cmd = match count_span {
                Some(c) => Command::DrawIndirectCount { buffer: buffer(args.0), offset: args.1, count_buffer: buffer(c.0), count_offset: c.1, max_count: max },
                None => Command::DrawIndirect { buffer: buffer(args.0), offset: args.1, count: max },
            };
            repair_pending_bind(this);
            if let Some(mut list) = super::vulkan(this) {
                let stream = list.stream_mut();
                if let Some(sets) = sets { stream.push(sets); }
                super::note_policy_draw(this);
                stream.push(cmd);
            }
            true
        }
        1 => {
            let sets = super::state::flush_roots_cmd(this, false);
            super::ei_phase::mark(super::ei_phase::Phase::Flush);
            victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_FLUSH);
            let cmd = match count_span {
                Some(c) => Command::DrawIndexedIndirectCount { buffer: buffer(args.0), offset: args.1, count_buffer: buffer(c.0), count_offset: c.1, max_count: max },
                None => Command::DrawIndexedIndirect { buffer: buffer(args.0), offset: args.1, count: max },
            };
            repair_pending_bind(this);
            if let Some(mut list) = super::vulkan(this) {
                let stream = list.stream_mut();
                if let Some(sets) = sets { stream.push(sets); }
                super::note_policy_draw(this);
                stream.push(cmd);
            }
            true
        }
        2 | 105 => {
            if v3_on {
                super::dispatch_lean::fast_v3::execute_indirect_dispatch(this, address, stride, max, args);
                return true;
            }
            if v2_on {
                v2::execute_indirect_dispatch(this, address, stride, max, args);
                return true;
            }
            let sets = super::state::flush_roots_cmd(this, true);
            super::ei_phase::mark(super::ei_phase::Phase::Flush);
            victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_FLUSH);
            if max == 1 {
                let hint = crate::dispatch_hint::hint(this as usize, Some(address));
                if let Some(mut list) = super::vulkan(this) {
                    let stream = list.stream_mut();
                    if let Some(sets) = sets {
                        stream.push(sets);
                    }
                    if let Some(hint) = hint {
                        stream.push(hint);
                    }
                    stream.push(Command::DispatchIndirect {
                        buffer: buffer(args.0),
                        offset: args.1,
                    });
                }
            } else {
                push_dispatch_indirect_run(this, sets, args.0, args.1, address, stride, max);
            }
            crate::ambient_gi::after_dispatch(this, 1, 1, 1);
            true
        }
        10 => {
            let sets = super::state::flush_roots_cmd(this, false);
            super::ei_phase::mark(super::ei_phase::Phase::Flush);
            victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_FLUSH);
            if crate::mesh_fallback::enabled() {
                if let Some(sets) = sets {
                    record(this, sets);
                }
                // One scratch region per draw: each command of the run is its own dispatch and draw.
                // A GPU-side count is only taken for one command: past the count the arguments are
                // whatever the producer left.
                if (count_span.is_some() && max > 1) || max > 64 {
                    tracing::warn!(max, counted = count_span.is_some(), "an indirect mesh draw run is too long for the compute fallback: dropped");
                    return true;
                }
                for i in 0..max {
                    let offset = args.1 + u64::from(i) * u64::from(stride);
                    crate::mesh_fallback::record(this, crate::mesh_fallback::Work::Indirect { buffer: args.0, offset });
                }
                return true;
            }
            let cmd = match count_span {
                Some(c) => Command::DrawMeshTasksIndirectCount {
                    buffer: buffer(args.0),
                    offset: args.1,
                    count_buffer: buffer(c.0),
                    count_offset: c.1,
                    max_count: max,
                },
                None => Command::DrawMeshTasksIndirect {
                    buffer: buffer(args.0),
                    offset: args.1,
                    count: max,
                },
            };
            repair_pending_bind(this);
            if let Some(mut list) = super::vulkan(this) {
                let stream = list.stream_mut();
                if let Some(sets) = sets {
                    stream.push(sets);
                }
                super::note_policy_draw(this);
                stream.push(cmd);
            }
            true
        }
        _ => unreachable!(),
    }
}

/// `CopyBufferRegion`: complete at the console's level once both sides
/// are host memory, which is exactly what the console's unified memory
/// makes them — so the stream names the two host addresses as the
/// buffers they are.
pub(super) fn copy_buffer(
    this: This,
    dst: u64,
    dst_offset: u64,
    src: u64,
    src_offset: u64,
    size: u64,
) {
    use victory_vulkan::stream::handles::buffer;
    // The stream names Vulkan buffers, and `src`/`dst` are the title's
    // host addresses: handed over as handles, the driver read them as
    // buffer objects and the copy engine faulted on a made-up device
    // address (Xid 31, CE0, FAULT_PDE) with no device loss reported, so
    // the queue's timeline never moved again. Each side is resolved to the
    // buffer it lies in, the way a vertex bind is, and a copy that one
    // side cannot hold is left out rather than sent.
    if size == 0 {
        return;
    }
    if let Some(at) = src.checked_add(src_offset) {
        crate::phys::vram_tiles::keep_whole(at, size);
    }
    if let Some(at) = dst.checked_add(dst_offset) {
        crate::phys::vram_tiles_wait::record_list(this as usize, &[(at, size)]);
        crate::phys::vram_tiles::written::note_range(at, size);
        crate::gpu_writes::uses::wrote(this as usize, at, size);
        crate::phys::vram_tiles::rare::note(&[(at, size)]);
    }
    let (Some(from), Some(to)) = (
        src.checked_add(src_offset).and_then(|at| crate::resource::device_span_for(at, size)),
        dst.checked_add(dst_offset).and_then(|at| crate::resource::device_span_for(at, size)),
    ) else {
        refused_copy("a side is in no mirrored heap or importable range", src, dst, size);
        return;
    };
    if from.2 < size || to.2 < size {
        refused_copy("a side's buffer ends before the copy does", src, dst, size);
        return;
    }
    if from.0 == to.0
        && from.1 < to.1.saturating_add(size)
        && to.1 < from.1.saturating_add(size)
    {
        refused_copy("overlapping copy within one buffer", src, dst, size);
        return;
    }
    for (span, base, offset) in [(from, src, src_offset), (to, dst, dst_offset)] {
        crate::phys::vram_shadow::args::note_place((span.0, span.1), base + offset, size);
    }
    record(
        this,
        Command::CopyBuffer {
            src: buffer(from.0),
            src_offset: from.1,
            dst: buffer(to.0),
            dst_offset: to.1,
            size,
        },
    );
}

/// Says (the first 8, then at powers of two) that a `CopyBufferRegion`
/// was not sent to the GPU, and why.
fn refused_copy(why: &'static str, src: u64, dst: u64, size: u64) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static REFUSED: AtomicU64 = AtomicU64::new(0);
    let n = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        tracing::warn!(
            refused = n,
            src = format_args!("{src:#x}"),
            dst = format_args!("{dst:#x}"),
            size,
            why,
            "a buffer copy left out of the stream"
        );
    }
}

/// Returns `(state, shaders)` when `draw` currently holds an unbound graphics
/// placeholder with known pass formats (eligible to re-check worker readiness
/// before emitting a draw).
fn pending_null_bind(
    draw: &crate::pipeline::draw_state::State,
) -> Option<(
    std::sync::Arc<crate::pipeline::draw_state::State>,
    crate::pipeline::draw_state::Shaders,
)> {
    let (cmd, shaders) = draw.bind.as_ref()?;
    let gfx = victory_vulkan::stream::handles::graphics();
    let is_null = matches!(
        cmd,
        Command::BindPipeline { point, pipeline, .. }
            if *point == gfx && victory_vulkan::stream::handles::pipeline_raw(*pipeline) == 0
    );
    if !is_null || shaders.is_empty() || draw.formats.is_none() {
        return None;
    }
    Some((std::sync::Arc::new(draw.clone()), std::sync::Arc::clone(shaders)))
}

/// If `set_pipeline` emitted a null placeholder for an async-compiling warm
/// pipeline and the worker finished before this draw was recorded, emits the
/// real pipeline bind, root sets, and dynamic state right before the draw.
/// Policy-skipped lists (e.g. skipped movies) are ignored in one atomic load,
/// and earlier `unbind` commands stay intact so `inject::passes` keeps its
/// ordinal alignment with `nulls`.
fn repair_pending_bind(this: This) { repair_pending_bind_v3(this); }

pub(super) fn repair_pending_bind_v3(this: This) -> bool {
    if this.is_null() { return false; }
    // SAFETY: the title passes one of our lists.
    let policy = unsafe { (*this.cast::<super::List>()).policy_draw.load(std::sync::atomic::Ordering::Relaxed) };
    if policy != crate::work_books::DRAW_NONE { return false; }
    let Some((state, shaders)) = crate::pipeline::draw_state::with_existing(this, |d| pending_null_bind(d)).flatten() else { return false; };
    if crate::pipeline::skipped_among(&shaders).is_some() { return false; }
    let Some(command) = crate::pipeline::vulkan::bind_command(&state, &shaders) else { return false; };
    let is_real = matches!(&command, Command::BindPipeline { pipeline, .. } if victory_vulkan::stream::handles::pipeline_raw(*pipeline) != 0);
    if !is_real { return false; }
    // Match `set_pipeline.rs` lock order: publish roots outside `list.vulkan`,
    // then push bind + sets + dynamic delta under `list.vulkan`.
    let offset = super::roots::ensure_published(this, false);
    let sets = crate::pipeline::vulkan::sets_command_at(offset);
    if let Some(mut list) = super::vulkan(this) {
        let stream = list.stream_mut();
        stream.push(command.clone());
        if let Some(sets) = sets { stream.push(sets); }
        crate::pipeline::draw_state::set_bind_and_delta(this, command, &shaders, |c| stream.push(c));
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::draw_state::State;
    use ash::vk::Handle as _;
    use victory_vulkan::stream::handles;

    #[test]
    fn pending_null_bind_filters_real_empty_and_no_format_states() {
        let mut state = State::default();
        assert!(pending_null_bind(&state).is_none());

        let pipe = crate::pipeline::tests_graphics_pipeline(&["pixel"], 7);
        let shaders = crate::pipeline::shaders_of(pipe);

        // Null bind without pass formats stays waiting for pass open.
        state.bind = Some((Command::unbind(handles::graphics()), std::sync::Arc::clone(&shaders)));
        assert!(pending_null_bind(&state).is_none());

        // Null bind with pass formats is eligible for readiness re-check.
        state.formats = Some(std::sync::Arc::new((vec![97], Some(130))));
        assert!(pending_null_bind(&state).is_some());

        // Already-bound non-null pipeline is ignored cleanly.
        state.bind = Some((
            Command::BindPipeline {
                point: handles::graphics(),
                pipeline: ash::vk::Pipeline::from_raw(0x1234),
                layout: Default::default(),
            },
            shaders,
        ));
        assert!(pending_null_bind(&state).is_none());
    }
}
