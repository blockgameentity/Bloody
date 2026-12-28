//! Vertex and index buffers: the title's own bytes, bound from its pointers.
//!
//! The console names memory by the address it holds. This backend mirrors
//! those addresses into device-memory heaps whose `VkBuffer` spans the same
//! bytes (`victory_vulkan::mirror`), so a view's address is an offset into a
//! buffer a command can name -- and a vertex shader finally has something to
//! fetch.
//!
//! Before this existed, a title's vertex data was CPU memory with no buffer
//! over it. Every draw was accepted, reached the driver and rasterised
//! nothing, so every frame was the pass's clear colour.

use parking_lot::Mutex;

use super::This;

/// Host addresses and stride of the bind in force at the current draw, updated
/// only by the injected bind immediately before that list's own draw.
pub(crate) static DRAW_HOST_VB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static DRAW_HOST_IB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static DRAW_STRIDE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The addresses of the bind in force, kept for `--frame-dump` only.
static DRAW_BINDS: Mutex<Option<(u64, u64, u32)>> = Mutex::new(None);

/// A `D3D12_VERTEX_BUFFER_VIEW`: an address, a size and a stride.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct VertexView {
    pub(super) address: u64,
    pub(super) size: u32,
    pub(super) stride: u32,
}

/// A `D3D12_INDEX_BUFFER_VIEW`: the same, with a format instead of a stride.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Captures the current title addresses at submission, after the title has
/// finished writing the buffers. A bind from another list cannot overwrite it.
pub(crate) fn capture_draw_bind() {
    crate::probe!("submit");
    use std::sync::atomic::Ordering::Relaxed;
    *DRAW_BINDS.lock() = Some((
        DRAW_HOST_VB.load(Relaxed),
        DRAW_HOST_IB.load(Relaxed),
        DRAW_STRIDE.load(Relaxed),
    ));
}

/// The title addresses saved by [`capture_draw_bind`].
pub(crate) fn captured_draw_bind() -> Option<(u64, u64, u32)> {
    *DRAW_BINDS.lock()
}

/// `IASetVertexBuffers`: each view's address as an offset into its heap.
///
/// A view whose address is in no mirrored heap is counted and the whole bind
/// dropped: binding a wrong buffer is a wrong picture no later frame can
/// explain, while a missing bind is a number a report can name.
pub(crate) extern "win64" fn vertex_buffers(
    this: This,
    start: u32,
    count: u32,
    views: *const VertexView,
) {
    crate::probe!("vertex_buffers");
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_OTHER_VERTEX_BUFFERS);
    if views.is_null() || count == 0 {
        return;
    }
    // SAFETY: the title passes `count` views.
    let views = unsafe { std::slice::from_raw_parts(views, count as usize) };
    if crate::list::defer::take(this, || crate::list::defer::Op::VertexBuffers { start, views: views.into() }) {
        return;
    }
    // A bind names a handful of buffers (D3D12 allows 16).
    let mut buffers: smallvec::SmallVec<[(victory_vulkan::stream::handles::Buffer, u64); 4]> =
        smallvec::SmallVec::with_capacity(views.len());
    for view in views {
        let want = u64::from(view.size);
        crate::phys::vram_tiles::keep_whole(view.address, want);
        match crate::resource::device_place_for(view.address, want) {
            Some((buffer, offset)) => {
                buffers.push((victory_vulkan::stream::handles::buffer(buffer), offset));
            }
            // The title's own allocator memory: imported as device memory on
            // first use, so a shader reads the bytes the title wrote there.
            None => {
                let imported = if want > 0 {
                    crate::resource::import_span_single(view.address, want)
                } else {
                    crate::resource::import_at(view.address)
                };
                match imported.and_then(|_| crate::resource::device_place_for(view.address, want)) {
                    Some((buffer, offset)) => {
                        // What the bind reaches against what the import covers: a
                        // fetch past the end of an imported range is unmapped
                        // device memory, which faults the GPU with no validation
                        // message at all. Said once, because the first bind decides
                        // whether every vertex read lands.
                        {
                            use std::sync::atomic::{AtomicBool, Ordering};
                            static SAID: AtomicBool = AtomicBool::new(false);
                            if !SAID.swap(true, Ordering::Relaxed) {
                                let base = view.address.saturating_sub(offset);
                                match crate::resource::import_covers(
                                    view.address,
                                    u64::from(view.size).max(u64::from(view.stride) * 3),
                                ) {
                                    Some((into, left)) => tracing::error!(
                                        address = format_args!("{:#x}", view.address),
                                        size = view.size,
                                        into,
                                        left,
                                        "a vertex bind reaches past the range its import covers: \
                                         every fetch past that point reads unmapped device memory"
                                    ),
                                    None => tracing::warn!(
                                        address = format_args!("{:#x}", view.address),
                                        size = view.size,
                                        base = format_args!("{base:#x}"),
                                        "a vertex bind is inside its import"
                                    ),
                                }
                            }
                        }
                        buffers.push((victory_vulkan::stream::handles::buffer(buffer), offset));
                    }
                    None => {
                        crate::resource::unmirrored(view.address);
                        return;
                    }
                }
            }
        }
    }
    // The stride is the pipeline's binding 0, not the command's: it becomes a
    // vertex input binding description for slot 0, so secondary slots
    // (`start > 0`) must not overwrite binding 0's stride or trigger the
    // 16-byte alpha-blend fallback.
    let first_stride = binding_zero_stride(start, views);
    if start == 0
        && let Some(view) = views.first()
    {
        if DRAW_HOST_VB.load(std::sync::atomic::Ordering::Relaxed) != view.address {
            DRAW_HOST_VB.store(view.address, std::sync::atomic::Ordering::Relaxed);
        }
        if DRAW_STRIDE.load(std::sync::atomic::Ordering::Relaxed) != view.stride {
            DRAW_STRIDE.store(view.stride, std::sync::atomic::Ordering::Relaxed);
        }
        // What the title's vertex bytes actually hold, once per distinct stride.
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SEEN_MASK: AtomicU64 = AtomicU64::new(0);
            static SEEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
            let first_for_stride = if view.stride < 256 && view.stride % 4 == 0 {
                let bit = 1u64 << (view.stride / 4);
                (SEEN_MASK.load(Ordering::Relaxed) & bit) == 0
                    && (SEEN_MASK.fetch_or(bit, Ordering::Relaxed) & bit) == 0
            } else {
                let mut seen = SEEN.lock();
                if seen.contains(&view.stride) {
                    false
                } else {
                    seen.push(view.stride);
                    true
                }
            };
            if first_for_stride {
                // SAFETY: the view names `size` bytes of title memory, which
                // outlives the read; 64 is well inside a vertex buffer.
                let words: Vec<u32> = if view.address != 0 {
                    unsafe {
                        std::slice::from_raw_parts(view.address as *const u32, 16).to_vec()
                    }
                } else {
                    Vec::new()
                };
                let floats: Vec<f32> = words.iter().map(|w| f32::from_bits(*w)).collect();
                let hex: Vec<String> = words.iter().map(|w| format!("{w:08x}")).collect();
                tracing::warn!(
                    address = format_args!("{:#x}", view.address),
                    size = view.size,
                    stride = view.stride,
                    first_floats = ?&floats[..floats.len().min(12)],
                    first_words = ?&hex[..hex.len().min(12)],
                    "the first vertex buffer's bytes"
                );
            }
        }
    }
    // The offsets the bind actually uses, against the addresses the views
    // name: a fetch reads from `address - offset`, so a mismatch here reads the
    // wrong vertex even with the right layout.
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            let offsets: Vec<u64> = buffers.iter().map(|(_, at)| *at).collect();
            let first_address = views.first().map(|v| v.address).unwrap_or(0);
            // The bytes the bind actually reads are the ones at the *view's*
            // address (the bind's offset is into the import, and import base +
            // that offset is the view), which `the first vertex buffer's bytes`
            // above already prints. What this line adds is the offset itself: a
            // bind far into its import is still legal, and knowing how far is
            // what separates "reads the wrong place" from "reads past the end".
            tracing::warn!(
                first = start,
                address = format_args!("{first_address:#x}"),
                mapped = crate::resource::device_place(first_address).is_some(),
                offsets = ?offsets,
                "the vertex bind's offsets"
            );
        }
    }
    // Update stride and vertex bind under one draw_state lock, reusing the
    // existing Arc buffer slice when the same buffers are bound again.
    let (command, stride_changed) = crate::pipeline::draw_state::edit(this, |d| {
        let stride_changed = first_stride != 0 && {
            let changed = d.stride != Some(first_stride);
            d.stride = Some(first_stride);
            changed
        };
        let reused = match &d.vertex {
            Some(victory_vulkan::stream::Command::BindVertexBuffers { first, buffers: old })
                if *first == start && old.as_ref() == buffers.as_slice() =>
            {
                Some(std::sync::Arc::clone(old))
            }
            _ => None,
        };
        let command = victory_vulkan::stream::Command::BindVertexBuffers {
            first: start,
            buffers: reused.unwrap_or_else(|| buffers[..].into()),
        };
        d.vertex = Some(command.clone());
        (command, stride_changed)
    });
    let Some(mut list) = super::vulkan(this) else {
        return;
    };
    let stream = list.stream_mut();
    // A changed stride is a changed vertex input, which is dynamic state:
    // the list's stream is told, and no pipeline is re-bound.
    if stride_changed {
        crate::pipeline::dynamic::delta_into(this, stream);
    }
    stream.push(command);
}

/// `IASetIndexBuffer`, translated the same way.
pub(crate) extern "win64" fn index_buffer(this: This, view: *const IndexView) {
    // SAFETY: the title passes a view or null.
    if crate::list::defer::take(this, || crate::list::defer::Op::IndexBuffer(unsafe { view.as_ref() }.copied())) {
        return;
    }
    crate::probe!("index_buffer");
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_OTHER_INDEX_BUFFER);
    // SAFETY: the title passes a view or null.
    let Some(view) = (unsafe { view.as_ref() }) else {
        return;
    };
    if DRAW_HOST_IB.load(std::sync::atomic::Ordering::Relaxed) != view.address {
        DRAW_HOST_IB.store(view.address, std::sync::atomic::Ordering::Relaxed);
    }
    let want = u64::from(view.size);
    crate::phys::vram_tiles::keep_whole(view.address, want);
    let place = crate::resource::device_place_for(view.address, want).or_else(|| {
        let imported = if want > 0 {
            crate::resource::import_span_single(view.address, want)
        } else {
            crate::resource::import_at(view.address)
        };
        imported.and_then(|_| crate::resource::device_place_for(view.address, want))
    });
    let Some((buffer, offset)) = place else {
        crate::resource::unmirrored(view.address);
        return;
    };
    // `DXGI_FORMAT_R16_UINT` is 57 (and 1 is the old shorthand); `R32_UINT` is 42.
    let index_type = if view.format == 57 || view.format == 1 {
        victory_vulkan::stream::handles::index16()
    } else {
        victory_vulkan::stream::handles::index32()
    };
    crate::phys::vram_shadow::args::note_place((buffer, offset), view.address, want);
    let command = victory_vulkan::stream::Command::BindIndexBuffer {
        buffer: victory_vulkan::stream::handles::buffer(buffer),
        offset,
        index_type,
        size: want,
    };
    crate::pipeline::draw_state::edit(this, |d| d.index = Some(command.clone()));
    let Some(mut list) = super::vulkan(this) else {
        return;
    };
    list.stream_mut().push(command);
}

/// The stride to record for binding 0 from `IASetVertexBuffers(start, views)`.
/// Secondary slots (`start > 0`) must not overwrite binding 0's stride.
#[inline]
pub(crate) fn binding_zero_stride(start: u32, views: &[VertexView]) -> u32 {
    if start == 0 {
        views.first().map(|v| v.stride).unwrap_or(0)
    } else {
        0
    }
}

/// The vertex/index addresses and stride in force *now*, at a draw's record
/// time (`captured_draw_bind` is the previous submission's last bind).
pub(crate) fn live_draw_bind() -> (u64, u64, u32) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAW_HOST_VB.load(Relaxed), DRAW_HOST_IB.load(Relaxed), DRAW_STRIDE.load(Relaxed))
}
