use ash::vk::Handle;

pub use ash::vk::Buffer;

/// A byte count, which is `u64` in Vulkan and in the console's API.
pub type DeviceSize = u64;

pub use ash::vk::Image;
pub use ash::vk::ImageLayout;
pub use ash::vk::ImageView;

/// The graphics bind point, for a caller that has no `ash` to name it.
pub fn graphics() -> ash::vk::PipelineBindPoint {
    ash::vk::PipelineBindPoint::GRAPHICS
}

/// A bind point, named without `ash` by a crate that has none.
pub type Point = ash::vk::PipelineBindPoint;

/// The compute bind point, for a dispatch's pipeline and sets.
pub fn compute() -> ash::vk::PipelineBindPoint {
    ash::vk::PipelineBindPoint::COMPUTE
}

/// The layout a rendering pass leaves its attachment in.
pub fn color_attachment() -> ImageLayout {
    ImageLayout::COLOR_ATTACHMENT_OPTIMAL
}

/// A buffer handle from the address a title holds, or the null handle
/// for the zero address the console uses for "none".
pub fn buffer(address: u64) -> Buffer {
    Buffer::from_raw(address)
}

/// An image handle from the number the caller holds: `victory-gpu` names
/// a title texture by the address of its record, and the image is that
/// number in a thinner type, exactly as `buffer` is for buffers.
pub fn image(address: u64) -> Image {
    Image::from_raw(address)
}

/// A view handle, likewise ([`image`]).
pub fn image_view(address: u64) -> ImageView {
    ImageView::from_raw(address)
}

/// An extent from two numbers, for a caller that has no `ash`.
pub fn extent(width: u32, height: u32) -> ash::vk::Extent2D {
    ash::vk::Extent2D { width, height }
}

/// Sixteen-bit indices.
pub fn index16() -> ash::vk::IndexType {
    ash::vk::IndexType::UINT16
}

/// Thirty-two-bit indices.
pub fn index32() -> ash::vk::IndexType {
    ash::vk::IndexType::UINT32
}

/// A viewport from the six floats a title states: `x, y, width, height,
/// min_depth, max_depth`.
///
/// The console's `RSSetViewports` is that rectangle, and `vk::Viewport`
/// is the same six numbers: the translation is a copy, done here so
/// `victory-gpu` needs no `ash`.
/// A scissor from a title's `RECT` (`left, top, right, bottom`): the same
/// top-left origin in both APIs (the viewport flip leaves framebuffer
/// coordinates alone); a negative edge is clamped to 0 as Vulkan requires.
pub fn scissor(rect: [i32; 4]) -> ash::vk::Rect2D {
    let (left, top) = (rect[0].max(0), rect[1].max(0));
    ash::vk::Rect2D {
        offset: ash::vk::Offset2D { x: left, y: top },
        extent: ash::vk::Extent2D {
            width: rect[2].saturating_sub(left).max(0) as u32,
            height: rect[3].saturating_sub(top).max(0) as u32,
        },
    }
}

pub fn viewport(rect: [f32; 6]) -> ash::vk::Viewport {
    ash::vk::Viewport {
        x: rect[0],
        // Flipped: the console's clip space has `+y` at the top of the
        // target and Vulkan's at the bottom, so a viewport of negative
        // height starting at the bottom edge is the console's own picture
        // the right way up (`VK_KHR_maintenance1`, core since 1.1).
        y: rect[1] + rect[3],
        width: rect[2],
        height: -rect[3],
        min_depth: rect[4],
        max_depth: rect[5],
    }
}

/// A format from the number `Image::format_bits` answers.
pub fn format(bits: i32) -> ash::vk::Format {
    use ash::vk::Handle as _;
    ash::vk::Format::from_raw(bits)
}

/// A format's number, the direction `format` reads.
pub fn format_bits(format: ash::vk::Format) -> i32 {
    format.as_raw()
}

/// A pipeline handle from its raw number (frame-dump and test streams).
pub fn pipeline(raw: u64) -> ash::vk::Pipeline {
    use ash::vk::Handle as _;
    ash::vk::Pipeline::from_raw(raw)
}

/// The null pipeline layout.
pub fn no_layout() -> ash::vk::PipelineLayout {
    ash::vk::PipelineLayout::null()
}

/// Raw handle value of a `VkBuffer`.
pub fn buffer_raw(buffer: ash::vk::Buffer) -> u64 {
    use ash::vk::Handle as _;
    buffer.as_raw()
}

/// Raw handle value of a `VkPipeline` for diagnostics and frame dumps.
pub fn pipeline_raw(pipeline: ash::vk::Pipeline) -> u64 {
    use ash::vk::Handle as _;
    pipeline.as_raw()
}

/// Raw handle value of a `VkImage` for diagnostics and frame dumps.
pub fn image_raw(image: ash::vk::Image) -> u64 {
    use ash::vk::Handle as _;
    image.as_raw()
}
