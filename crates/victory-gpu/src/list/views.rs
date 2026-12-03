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

/// The vertex bind in force, and the index bind in force.
///
/// A console title's `IASetVertexBuffers` is title-wide; Vulkan's is per
/// command buffer, and every list here becomes its own buffer. The lists that
/// draw therefore need the bind re-inserted into them, exactly as
/// `pipeline::vulkan::current_bind` is for the pipeline -- without it a draw
/// is `VUID-vkCmdDraw-None-04007` ("vertex input binding was not bound") in
/// every list but the one the title called it on.
static LAST: std::sync::LazyLock<
    arc_swap::ArcSwapOption<(victory_vulkan::stream::Command, Option<victory_vulkan::stream::Command>)>,
> = std::sync::LazyLock::new(arc_swap::ArcSwapOption::empty);

/// Host addresses and stride of the most recent VB/IB binds (for `--frame-dump`).
pub(crate) static LAST_HOST_VB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static LAST_HOST_IB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static LAST_STRIDE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Host addresses and stride of the bind in force at the current draw. The
/// `LAST_*` values above track calls on other lists too; these are updated
/// only by the injected bind immediately before that list's own draw.
pub(crate) static DRAW_HOST_VB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static DRAW_HOST_IB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static DRAW_STRIDE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The addresses of the bind in force, kept for `--frame-dump` only.
static DRAW_BINDS: Mutex<Option<(u64, u64, u32)>> = Mutex::new(None);

/// The vertex and index binds in force, for a list that draws (wait-free read).
pub(crate) fn current_bind()
-> Option<(victory_vulkan::stream::Command, Option<victory_vulkan::stream::Command>)> {
    LAST.load().as_deref().cloned()
}

/// Remembers a vertex bind as the one in force.
fn remember_vertex(command: victory_vulkan::stream::Command) {
    let index = LAST.load().as_deref().and_then(|(_, index)| index.clone());
    LAST.store(Some(std::sync::Arc::new((command, index))));
}

/// Remembers an index bind as the one in force.
fn remember_index(command: victory_vulkan::stream::Command) {
    let vertex = LAST.load().as_deref().map(|(vertex, _)| vertex.clone());
    let next = match vertex {
        Some(vertex) => (vertex, Some(command)),
        // An index bind with no vertex bind yet: kept on its own so the pair is
        // still what a later list gets.
        None => (command.clone(), Some(command)),
    };
    LAST.store(Some(std::sync::Arc::new(next)));
}

/// A `D3D12_VERTEX_BUFFER_VIEW`: an address, a size and a stride.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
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
    if views.is_null() || count == 0 {
        return;
    }
    #[cfg(not(windows))]
    crate::pipeline::probe::enter(this as usize);
    // SAFETY: the title passes `count` views.
    let views = unsafe { std::slice::from_raw_parts(views, count as usize) };
    let mut buffers = Vec::with_capacity(views.len());
    for view in views {
        match crate::resource::device_place(view.address) {
            Some((buffer, offset)) => {
                buffers.push((victory_vulkan::stream::handles::buffer(buffer), offset));
            }
            // The title's own allocator memory: imported as device memory on
            // first use, so a shader reads the bytes the title wrote there.
            None => match crate::resource::import_at(view.address) {
                Some(buffer) => {
                    let base = crate::resource::imported_base(view.address)
                        .unwrap_or(view.address);
                    // What the bind reaches against what the import covers: a
                    // fetch past the end of an imported range is unmapped
                    // device memory, which faults the GPU with no validation
                    // message at all. Said once, because the first bind decides
                    // whether every vertex read lands.
                    {
                        use std::sync::atomic::{AtomicBool, Ordering};
                        static SAID: AtomicBool = AtomicBool::new(false);
                        if !SAID.swap(true, Ordering::Relaxed) {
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
                    buffers.push((
                        victory_vulkan::stream::handles::buffer(buffer),
                        view.address - base,
                    ));
                }
                None => {
                    crate::resource::unmirrored(view.address);
                    return;
                }
            },
        }
    }
    // The stride is the pipeline's, not the command's: it becomes a vertex
    // input binding description, so it is recorded here before the bind. A
    // title states it once per view and the pipeline is made on first bind,
    // which is why this is state rather than an argument.
    if let Some(view) = views.first() {
        LAST_HOST_VB.store(view.address, std::sync::atomic::Ordering::Relaxed);
        DRAW_HOST_VB.store(view.address, std::sync::atomic::Ordering::Relaxed);
        DRAW_STRIDE.store(view.stride, std::sync::atomic::Ordering::Relaxed);
        LAST_STRIDE.store(view.stride, std::sync::atomic::Ordering::Relaxed);
        let stride_changed = crate::pipeline::vulkan::set_stride(view.stride);
        if stride_changed
            && let Some((_, shaders)) = crate::pipeline::vulkan::current_bind()
            && let Some(command) = crate::pipeline::vulkan::bind_command(&shaders)
        {
            crate::pipeline::vulkan::crossed(this as usize, &shaders);
            crate::pipeline::vulkan::remember_bind(&shaders, command.clone());
            if let Some(mut list) = super::vulkan(this) {
                list.stream_mut().push(command);
                if let Some(sets) = crate::pipeline::vulkan::sets_command() {
                    list.stream_mut().push(sets);
                }
            }
        }
        // What the title's vertex bytes actually hold, once per distinct stride.
        {
            static SEEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
            let first_for_stride = {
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
    let command = victory_vulkan::stream::Command::BindVertexBuffers { first: start, buffers };
    remember_vertex(command.clone());
    let Some(mut list) = super::vulkan(this) else {
        return;
    };
    list.stream_mut().push(command);
}

/// `IASetIndexBuffer`, translated the same way.
pub(crate) extern "win64" fn index_buffer(this: This, view: *const IndexView) {
    // SAFETY: the title passes a view or null.
    let Some(view) = (unsafe { view.as_ref() }) else {
        return;
    };
    LAST_HOST_IB.store(view.address, std::sync::atomic::Ordering::Relaxed);
    DRAW_HOST_IB.store(view.address, std::sync::atomic::Ordering::Relaxed);
    let Some((buffer, offset)) = crate::resource::device_place(view.address) else {
        let Some(buffer) = crate::resource::import_at(view.address) else {
            crate::resource::unmirrored(view.address);
            return;
        };
        // `DXGI_FORMAT_R16_UINT` is 57 (and 1 is the old shorthand); `R32_UINT` is 42.
        let index_type = if view.format == 57 || view.format == 1 {
            victory_vulkan::stream::handles::index16()
        } else {
            victory_vulkan::stream::handles::index32()
        };
        let command = victory_vulkan::stream::Command::BindIndexBuffer {
            buffer: victory_vulkan::stream::handles::buffer(buffer),
            offset: view.address
                - crate::resource::imported_base(view.address)
                    .unwrap_or(view.address),
            index_type,
            size: u64::from(view.size),
        };
        remember_index(command.clone());
        if let Some(mut list) = super::vulkan(this) {
            list.stream_mut().push(command);
        }
        return;
    };
    let Some(mut list) = super::vulkan(this) else {
        return;
    };
    // `DXGI_FORMAT_R16_UINT` is 57 (and 1 is the old shorthand); `R32_UINT` is 42.
    let index_type = if view.format == 57 || view.format == 1 {
        victory_vulkan::stream::handles::index16()
    } else {
        victory_vulkan::stream::handles::index32()
    };
    list.stream_mut()
        .push(victory_vulkan::stream::Command::BindIndexBuffer {
            buffer: victory_vulkan::stream::handles::buffer(buffer),
            offset,
            index_type,
            size: u64::from(view.size),
        });
}
