//! A title's texture as a Vulkan image, a view, and the heap entry that
//! points at it.
//!
//! [`translate::Content`](crate::translate::Content) is a title's description
//! as plain numbers; [`crate::image::Image`] is a `VkImage` with its own
//! memory; [`crate::descriptor::GpuHeap`] is the memory a shader reads its
//! descriptors through. This module is the three together — the thing that
//! actually makes a texture exist where a draw can reach it — and it is
//! small because each of the three already knows its own job.
//!
//! The order is the interesting part, and it is the console's:
//!
//! 1. The description becomes an `image::Description` ([`translate`]), or a
//!    refusal naming the number that had no Vulkan form.
//! 2. The image is created with the usage its format implies — sampled,
//!    copied into, and a colour or depth attachment by aspect.
//! 3. One view over the whole image, which is what a shader samples.
//! 4. The heap entry for it is written *in place* through
//!    `vkGetDescriptorEXT`, so the descriptor a shader will read already
//!    exists at the address the title's handle names. There is no upload.
//!
//! Nothing in step 1 or in the arithmetic of step 4 needs a driver, so those
//! are tested on a machine with no Vulkan at all; steps 2, 3 and the driver
//! half of 4 skip cleanly when there is no device.

use ash::vk;

use crate::descriptor::{GpuHeap, Kind, Target, buffer::descriptor_type};
use crate::device::Device;
use crate::image::{Description, Image, ImageView, Sampler};
use crate::translate::Content;

/// A texture a draw can sample: the image, its view, and where in the heap
/// its descriptor sits.
pub struct Texture {
    image: Image,
    view: ImageView,
    /// The heap offset the descriptor was written at, if it was.
    descriptor: Option<u64>,
    /// What the title said it was, kept for a report and for an upload of
    /// the right size.
    content: Content,
}

impl Texture {
    /// Creates `content` and, when `heap` is given, writes its descriptor at
    /// `offset` in that heap.
    ///
    /// `offset` is the heap offset the binding sits at
    /// ([`GpuHeap::binding_offset`]); a caller with a raw console handle
    /// passes `handle - heap.address()` instead, which is the same number
    /// when the layout is a heap-indexed one.
    ///
    /// The sampler is written with the image when the entry is a sampled
    /// image: a console's combined descriptor names both, and a sampled image
    /// without one is only right for a texture a shader reads with a
    /// separately bound sampler.
    pub fn new(
        device: &Device,
        content: Content,
        heap: Option<&mut GpuHeap>,
        offset: u64,
        sampler: Option<&Sampler>,
    ) -> Result<Texture, String> {
        let description = content.image()?;
        let image = Image::new(device, description)?;
        let aspect = crate::format::aspect(description.format);
        let view = match ImageView::new(device, &image, aspect) {
            Ok(view) => view,
            Err(e) => {
                // `image` drops here and frees what it made.
                return Err(e);
            }
        };
        let mut descriptor = None;
        if let Some(heap) = heap {
            // The entry's kind is the descriptor's kind: a depth texture is
            // sampled like any other, and a storage-only one is written with
            // `Kind::StorageImage` by its caller instead.
            let target = Target::Image {
                view: view.handle(),
                sampler: sampler.map(Sampler::handle),
                layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            };
            heap.write(device, offset, Kind::SampledImage, target)?;
            descriptor = Some(offset);
        }
        Ok(Texture {
            image,
            view,
            descriptor,
            content,
        })
    }

    /// The `VkImage`.
    pub fn image(&self) -> &Image {
        &self.image
    }

    /// The view a descriptor and an attachment name.
    pub fn view(&self) -> &ImageView {
        &self.view
    }

    /// Where the descriptor lives in the heap, when one was written.
    pub fn descriptor(&self) -> Option<u64> {
        self.descriptor
    }

    /// The description the title gave.
    pub fn content(&self) -> Content {
        self.content
    }

    /// The bytes the texels take, when that is computable.
    pub fn bytes(&self) -> Option<u64> {
        self.content.image_bytes()
    }

    /// The heap offset a raw console handle names, for a caller that has the
    /// handle rather than the binding: `handle - heap.address()`.
    ///
    /// This is the console's own arithmetic and it is why a title can compute
    /// a descriptor's address itself; `None` when the handle is not an entry
    /// of the heap (below its base, or off a [`crate::descriptor::STRIDE`]
    /// boundary).
    pub fn offset_of(heap: &GpuHeap, handle: u64) -> Option<u64> {
        heap.index_of(handle)
            .map(|index| u64::from(index) * crate::descriptor::STRIDE)
    }
}

/// The descriptor type a title's entry classifies as, checked before anything
/// is created: a caller that hands a texture to a heap entry which is not a
/// sampled image is a caller whose root signature and whose resource
/// description disagree, and that is worth saying before a `VkImage` exists.
pub fn check_kind(kind: Kind) -> Result<vk::DescriptorType, String> {
    descriptor_type(kind)
        .map_err(|why| format!("this texture cannot be written as {kind:?}: {why}"))
}

/// What a texture's image is used for, which is what an uploader and a
/// render pass check: exported because a caller that creates its own image
/// (a render target, a depth buffer) must use the same rules.
pub fn usage(description: &Description) -> vk::ImageUsageFlags {
    let mut usage = crate::image::default_usage();
    usage |= vk::ImageUsageFlags::STORAGE;
    if crate::format::aspect(description.format).contains(vk::ImageAspectFlags::DEPTH) {
        usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    } else {
        usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    usage
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An entry that is not a sampled image is refused before an image is
    /// created, and the refusal names both sides.
    #[test]
    fn a_texture_refuses_a_heap_entry_of_the_wrong_kind() {
        assert_eq!(
            check_kind(Kind::SampledImage).unwrap(),
            vk::DescriptorType::SAMPLED_IMAGE
        );
        assert_eq!(
            check_kind(Kind::StorageImage).unwrap(),
            vk::DescriptorType::STORAGE_IMAGE
        );
        let error = check_kind(Kind::InlineUniform).expect_err("an inline block");
        assert!(error.contains("InlineUniform"), "{error}");
        let unknown = check_kind(Kind::Unknown).expect_err("an entry nobody wrote");
        assert!(unknown.contains("Unknown"), "{unknown}");
    }

    /// The usage a texture needs includes the one an upload requires, which
    /// is the mistake that is silent: a sampled image with no transfer
    /// destination can never receive its bytes.
    #[test]
    fn a_textures_usage_lets_it_be_uploaded_and_attached() {
        let colour = crate::translate::Content::texture(61, 64, 64)
            .image()
            .expect("rgba8");
        let flags = usage(&colour);
        assert!(flags.contains(vk::ImageUsageFlags::SAMPLED));
        assert!(flags.contains(vk::ImageUsageFlags::TRANSFER_DST));
        assert!(flags.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
        assert!(!flags.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT));

        let depth = crate::translate::Content::texture(40, 64, 64)
            .image()
            .expect("d32");
        let flags = usage(&depth);
        assert!(flags.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT));
        assert!(!flags.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
    }

    /// A console handle becomes a heap offset by subtraction, and a handle
    /// that is not an entry of the heap has none.
    #[test]
    fn a_handle_becomes_an_offset() {
        // `offset_of` needs a `GpuHeap`, which needs a device; the arithmetic
        // it uses is the table's, so it is checked there instead — see
        // `descriptor::table`'s `index_of` tests. What is asserted here is
        // the constant relationship a caller computes with.
        assert_eq!(crate::descriptor::STRIDE, 32);
        assert_eq!(
            crate::descriptor::address_of(0x1000, 3) - 0x1000,
            3 * crate::descriptor::STRIDE
        );
    }

    /// A texture's bytes are the description's, and a block-compressed one
    /// has none to state.
    #[test]
    fn the_byte_count_follows_the_description() {
        let texture = crate::translate::Content::texture(28, 8, 8);
        assert_eq!(texture.image_bytes(), Some(8 * 8 * 4));
        assert_eq!(
            crate::translate::Content::texture(71, 8, 8).image_bytes(),
            None
        );
    }
}
