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

use super::This;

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
                    let base = crate::resource::imported_base(view.address);
                    let offset = view.address - base.unwrap_or(view.address);
                    buffers.push((victory_vulkan::stream::handles::buffer(buffer), offset));
                }
                None => {
                    crate::resource::unmirrored(view.address);
                    return;
                }
            },
        }
    }
    let Some(mut list) = super::vulkan(this) else {
        return;
    };
    list.stream_mut()
        .push(victory_vulkan::stream::Command::BindVertexBuffers {
            first: start,
            buffers,
        });
}

/// `IASetIndexBuffer`, translated the same way.
pub(crate) extern "win64" fn index_buffer(this: This, view: *const IndexView) {
    // SAFETY: the title passes a view or null.
    let Some(view) = (unsafe { view.as_ref() }) else {
        return;
    };
    let Some((buffer, offset)) = crate::resource::device_place(view.address) else {
        let Some(buffer) = crate::resource::import_at(view.address) else {
            crate::resource::unmirrored(view.address);
            return;
        };
        let base = crate::resource::imported_base(view.address).unwrap_or(view.address);
        let offset = view.address - base;
        let index_type = if view.format == 1 {
            victory_vulkan::stream::handles::index16()
        } else {
            victory_vulkan::stream::handles::index32()
        };
        if let Some(mut list) = super::vulkan(this) {
            list.stream_mut()
                .push(victory_vulkan::stream::Command::BindIndexBuffer {
                    buffer: victory_vulkan::stream::handles::buffer(buffer),
                    offset,
                    index_type,
                });
        }
        return;
    };
    let Some(mut list) = super::vulkan(this) else {
        return;
    };
    // The console's `DXGI_FORMAT`: 1 is `R16_UINT` and 2 `R32_UINT`.
    let index_type = if view.format == 1 {
        victory_vulkan::stream::handles::index16()
    } else {
        victory_vulkan::stream::handles::index32()
    };
    list.stream_mut()
        .push(victory_vulkan::stream::Command::BindIndexBuffer {
            buffer: victory_vulkan::stream::handles::buffer(buffer),
            offset,
            index_type,
        });
}
