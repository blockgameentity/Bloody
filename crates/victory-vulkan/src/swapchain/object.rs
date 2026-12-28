//! The swapchain object: created from the policy, acquired from and
//! presented through.
//!
//! Creation cannot be decided in the abstract — the surface's formats,
//! present modes and capabilities are the machine's — but *how* to decide is
//! ([`super`]), and this only carries the decisions out. The three results
//! Vulkan returns that are not failures (`SUBOPTIMAL_KHR`, `NOT_READY`,
//! `OUT_OF_DATE`) are classified here so a caller cannot mistake them for
//! errors, which is the mistake that turns a resize into a crash.

use ash::vk;

use super::{choose_format, choose_present_mode, composite_alpha, enclosing_extent, image_count};

/// What a swapchain can tell its caller after an acquire or a present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// The image is ours to draw into, or was presented.
    Ok,
    /// Presented, but the surface no longer matches this swapchain: draw one
    /// more frame and then rebuild.
    Suboptimal,
    /// The swapchain is out of date and must be rebuilt before anything
    /// else; every image is now invalid.
    OutOfDate,
    /// Nothing was presented because the queue was full (`MAILBOX` and
    /// `IMMEDIATE` only). Not an error, and worth retrying.
    NotReady,
}

/// The surface to present on, and the window's current size.
///
/// Grouped because they always travel together and they are what the caller
/// — the window layer — actually knows; the rest of what
/// `vkCreateSwapchainKHR` wants is the machine's, and is discovered here.
#[derive(Clone, Copy, Debug)]
pub struct Surface {
    /// The `VkSurfaceKHR` created from the window's handles.
    pub handle: vk::SurfaceKHR,
    /// The window's client area, which the surface may outlive.
    pub width: u32,
    /// As `width`.
    pub height: u32,
}

/// The swapchain and the images behind it.
pub struct Swapchain {
    device: crate::device::DeviceTable,
    loader: ash::khr::swapchain::Device,
    handle: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    /// One view per image, over its whole colour aspect: what a dynamic
    /// rendering pass names. Created with the swapchain because a frame
    /// cannot be recorded without one, and destroyed with it because a view
    /// outliving its image is a dangling handle.
    views: Vec<vk::ImageView>,
    format: vk::SurfaceFormatKHR,
    extent: vk::Extent2D,
    mode: vk::PresentModeKHR,
    /// The modes [`Swapchain::present_with`] may switch to without a new
    /// swapchain (swapchain_maintenance1), `mode` included; empty without it.
    compatible: Vec<vk::PresentModeKHR>,
    /// Whether presents carry ids (`PRESENT_ID_2`).
    ids: bool,
    /// `vkWaitForPresent2KHR`, when the swapchain was made for it.
    wait2: Option<ash::khr::present_wait2::Device>,
    /// Application-controlled exclusive full screen was acquired on this swapchain.
    fse_acquired: Option<ash::Instance>,
}

/// What a caller wants of a swapchain beyond the defaults.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// A `UNORM` format over an `SRGB` one, and images that take a transfer
    /// destination: the title's frames are already display-encoded, and a
    /// blit into an `_SRGB` image would encode them twice.
    pub blit: bool,
    /// The device has `VK_EXT_swapchain_maintenance1`: record the modes the
    /// swapchain can switch between, so a present may name one.
    pub maintenance: bool,
    /// Ids on presents (`VK_KHR_present_id2`), when the surface supports it.
    pub present_ids: bool,
    /// Waits on those ids (`VK_KHR_present_wait2`), when the surface supports it.
    pub present_waits: bool,
    /// A present mode to prefer over `VICTORY_PRESENT`'s, if the surface has it.
    pub mode: Option<vk::PresentModeKHR>,
    /// Exclusive full screen (Windows, `VK_EXT_full_screen_exclusive`), from
    /// [`super::fullscreen::plan_from_env`]; `None` = say nothing.
    pub full_screen: Option<super::fullscreen::Request>,
}

impl Swapchain {
    /// Creates a swapchain on `surface` from what it reports.
    ///
    /// The policy functions refuse to invent values: a surface with no
    /// format, or a window with a zero extent, is an error rather than a
    /// guess, because a guess is a black screen that looks like a shader
    /// bug.
    pub fn new(
        instance: &ash::Instance,
        surface_loader: &ash::khr::surface::Instance,
        device: &ash::Device,
        physical: vk::PhysicalDevice,
        surface: Surface,
        old: Option<vk::SwapchainKHR>,
    ) -> Result<Swapchain, String> {
        Swapchain::with_options(
            instance,
            surface_loader,
            device,
            physical,
            surface,
            old,
            Options::default(),
        )
    }

    /// [`Swapchain::new`] with [`Options`].
    pub fn with_options(
        instance: &ash::Instance,
        surface_loader: &ash::khr::surface::Instance,
        device: &ash::Device,
        physical: vk::PhysicalDevice,
        surface: Surface,
        old: Option<vk::SwapchainKHR>,
        options: Options,
    ) -> Result<Swapchain, String> {
        Self::with_hdr_options(
            instance,
            surface_loader,
            device,
            physical,
            surface,
            old,
            options,
            super::hdr::HdrOptions::for_blit(options.blit),
        )
    }

    /// [`Swapchain::with_options`] with explicit [`super::hdr::HdrOptions`].
    #[allow(clippy::too_many_arguments)]
    pub fn with_hdr_options(
        instance: &ash::Instance,
        surface_loader: &ash::khr::surface::Instance,
        device: &ash::Device,
        physical: vk::PhysicalDevice,
        surface: Surface,
        old: Option<vk::SwapchainKHR>,
        options: Options,
        hdr: super::hdr::HdrOptions,
    ) -> Result<Swapchain, String> {
        let Surface {
            handle: surface,
            width,
            height,
        } = surface;
        // SAFETY: the surface belongs to `instance`, which the caller owns.
        let formats =
            unsafe { surface_loader.get_physical_device_surface_formats(physical, surface) }
                .map_err(|e| format!("surface formats: {e}"))?;
        crate::hdr::record_surface_caps(crate::surface::HdrCaps::from_formats(&formats));
        let hdr_luminance = hdr.resolve_luminance();
        let format = if options.blit {
            super::choose_blit_format_for(&formats, hdr_luminance.is_some())
        } else {
            choose_format(&formats)
        };

        // SAFETY: as above.
        let modes =
            unsafe { surface_loader.get_physical_device_surface_present_modes(physical, surface) }
                .map_err(|e| format!("surface present modes: {e}"))?;
        let present_mode = options
            .mode
            .filter(|m| modes.contains(m))
            .unwrap_or_else(|| choose_present_mode(&modes));

        // SAFETY: as above.
        let caps =
            unsafe { surface_loader.get_physical_device_surface_capabilities(physical, surface) }
                .map_err(|e| format!("surface capabilities: {e}"))?;

        // A zero-sized window is legal (a minimised one), and Vulkan refuses
        // a zero extent. The policy clamps to the surface's minimum, which is
        // what the window will come back to; the caller rebuiled on resize.
        let extent = enclosing_extent(width, height, caps.min_image_extent, caps.max_image_extent);
        if extent.width == 0 || extent.height == 0 {
            return Err("the window has no area".to_owned());
        }
        let images = image_count(caps.min_image_count, caps.max_image_count);

        let mut usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
        if options.blit {
            if !caps
                .supported_usage_flags
                .contains(vk::ImageUsageFlags::TRANSFER_DST)
            {
                return Err(
                    "the surface does not allow TRANSFER_DST images, so a frame cannot be blitted into it"
                        .to_owned(),
                );
            }
            usage |= vk::ImageUsageFlags::TRANSFER_DST;
            // So `VICTORY_WINDOW_CAPTURE` can read the image back, when it is allowed.
            if caps
                .supported_usage_flags
                .contains(vk::ImageUsageFlags::TRANSFER_SRC)
            {
                usage |= vk::ImageUsageFlags::TRANSFER_SRC;
            }
        }
        let support = if options.present_ids || options.present_waits {
            super::maintenance::surface_support(instance, physical, surface)
        } else {
            super::maintenance::SurfaceSupport::default()
        };
        let ids = options.present_ids && support.present_id2;
        let waits = ids && options.present_waits && support.present_wait2;
        let mut flags = vk::SwapchainCreateFlagsKHR::empty();
        if ids {
            flags |= vk::SwapchainCreateFlagsKHR::PRESENT_ID_2;
        }
        if waits {
            flags |= vk::SwapchainCreateFlagsKHR::PRESENT_WAIT_2;
        }
        let compatible = if options.maintenance
            && std::env::var_os("VICTORY_PRESENT_INPLACE").is_some_and(|v| v == "1")
        {
            super::maintenance::compatible_modes(instance, physical, surface, present_mode)
        } else {
            Vec::new()
        };
        let images = if compatible.len() > 1 {
            let most = super::maintenance::min_images_for(instance, physical, surface, &compatible);
            image_count(caps.min_image_count.max(most), caps.max_image_count)
        } else {
            images
        };
        let modes_info =
            vk::SwapchainPresentModesCreateInfoKHR::default().present_modes(&compatible);
        let mut create = vk::SwapchainCreateInfoKHR::default()
            .flags(flags)
            .surface(surface)
            .min_image_count(images)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(composite_alpha(caps.supported_composite_alpha))
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old.unwrap_or(vk::SwapchainKHR::null()));
        if compatible.len() > 1 {
            create.p_next = std::ptr::from_ref(&modes_info).cast();
        }
        let mut fse = options.full_screen.and_then(super::fullscreen::Chain::new);
        if let Some(chain) = fse.as_mut() {
            create.p_next = chain.link(create.p_next);
        }

        let loader = ash::khr::swapchain::Device::load(instance, device);
        // SAFETY: every handle in `create` is valid for `device`.
        let handle = unsafe { loader.create_swapchain(&create, None) }
            .map_err(|e| format!("vkCreateSwapchainKHR: {e}"))?;
        let fse_acquired = fse
            .as_ref()
            .filter(|chain| chain.mode == super::fullscreen::Mode::ApplicationControlled)
            .and_then(|_| super::fullscreen::acquire(instance, device, handle).then(|| instance.clone()));

        // SAFETY: the swapchain was just created.
        let images = unsafe { loader.get_swapchain_images(handle) }
            .map_err(|e| format!("vkGetSwapchainImagesKHR: {e}"))?;

        let views = match make_views(device, &images, format.format) {
            Ok(views) => views,
            Err(e) => {
                // SAFETY: the swapchain was created above and owns the
                // images; nothing has a view of them yet.
                unsafe { loader.destroy_swapchain(handle, None) };
                return Err(e);
            }
        };
        if format.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT
            && let Some(lum) = hdr_luminance
        {
            super::hdr::apply_hdr_metadata(instance, device, handle, lum);
        }
        crate::vram_ledger::swapchain_made(device, handle, images.len(), extent);
        Ok(Swapchain {
            device: crate::device::DeviceTable::of(&device),
            loader,
            handle,
            images,
            views,
            format,
            extent,
            mode: present_mode,
            compatible,
            ids,
            wait2: waits.then(|| ash::khr::present_wait2::Device::load(instance, device)),
            fse_acquired,
        })
    }

    /// The modes a present may name without a new swapchain: more than one only
    /// with swapchain_maintenance1 and a surface that allows it.
    pub fn compatible_modes(&self) -> &[vk::PresentModeKHR] {
        &self.compatible
    }

    /// Whether presents carry ids.
    pub fn has_ids(&self) -> bool {
        self.ids
    }

    /// Whether [`wait_present`](Self::wait_present) works.
    pub fn can_wait(&self) -> bool {
        self.wait2.is_some()
    }

    /// Waits until present `id` is on the screen, or `timeout_ns` passes.
    /// `Ok(true)` when it is, `Ok(false)` on timeout.
    pub fn wait_present(&self, id: u64, timeout_ns: u64) -> Result<bool, String> {
        let Some(wait) = &self.wait2 else {
            return Err("this swapchain was not made for present waits".to_owned());
        };
        let info = vk::PresentWait2InfoKHR::default()
            .present_id(id)
            .timeout(timeout_ns);
        // SAFETY: the swapchain is ours and was made with PRESENT_WAIT_2.
        match unsafe { (wait.fp().wait_for_present2_khr)(self.device.handle(), self.handle, &info) }
        {
            vk::Result::SUCCESS => Ok(true),
            vk::Result::TIMEOUT => Ok(false),
            vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::SUBOPTIMAL_KHR => Ok(true),
            other => Err(format!("vkWaitForPresent2KHR: {other}")),
        }
    }

    /// The present mode the swapchain was created with.
    pub fn present_mode(&self) -> vk::PresentModeKHR {
        self.mode
    }

    /// The swapchain handle, for a present.
    pub fn handle(&self) -> vk::SwapchainKHR {
        self.handle
    }

    /// The format the images were created with.
    pub fn format(&self) -> vk::SurfaceFormatKHR {
        self.format
    }

    /// Whether the swapchain presents in HDR10 ST.2084 PQ colour space.
    pub fn is_hdr(&self) -> bool {
        self.format.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT
    }

    /// The size every image has.
    pub fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    /// The images, in the order Vulkan indexes them.
    pub fn images(&self) -> &[vk::Image] {
        &self.images
    }

    /// One view per image, over the colour aspect of the whole image.
    ///
    /// In the order [`images`](Self::images) is, so the index an acquire
    /// returns indexes both.
    pub fn views(&self) -> &[vk::ImageView] {
        &self.views
    }

    /// Acquires the next image, classifying the results that are not
    /// failures.
    pub fn acquire(
        &self,
        signal: vk::Semaphore,
        fence: vk::Fence,
    ) -> Result<(u32, Status), String> {
        // SAFETY: the swapchain and the semaphore are the caller's valid
        // handles.
        match unsafe {
            self.loader
                .acquire_next_image(self.handle, u64::MAX, signal, fence)
        } {
            Ok((index, false)) => Ok((index, Status::Ok)),
            Ok((index, true)) => Ok((index, Status::Suboptimal)),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok((0, Status::OutOfDate)),
            Err(e) => Err(format!("vkAcquireNextImageKHR: {e}")),
        }
    }

    /// [`Swapchain::acquire`] that gives up after `timeout_ns` (`Status::NotReady`):
    /// a compositor that stopped releasing images (a blanked screen, a window
    /// nobody asks frames for) would otherwise hold the caller for good.
    pub fn acquire_within(
        &self,
        signal: vk::Semaphore,
        fence: vk::Fence,
        timeout_ns: u64,
    ) -> Result<(u32, Status), String> {
        // SAFETY: as `acquire`.
        match unsafe {
            self.loader
                .acquire_next_image(self.handle, timeout_ns, signal, fence)
        } {
            Ok((index, false)) => Ok((index, Status::Ok)),
            Ok((index, true)) => Ok((index, Status::Suboptimal)),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok((0, Status::OutOfDate)),
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => Ok((0, Status::NotReady)),
            Err(e) => Err(format!("vkAcquireNextImageKHR: {e}")),
        }
    }

    /// Presents `index` on `queue`, classifying the results that are not
    /// failures.
    pub fn present(
        &self,
        queue: vk::Queue,
        index: u32,
        wait: vk::Semaphore,
    ) -> Result<Status, String> {
        self.present_with(
            queue,
            index,
            wait,
            super::maintenance::PresentExtras::default(),
        )
    }

    /// Lightweight cloneable handle for presenting on a background worker thread.
    /// Caller must drain all queued presents before dropping the `Swapchain` or its semaphores.
    pub(crate) fn present_handle(&self) -> PresentHandle {
        PresentHandle {
            loader: self.loader.clone(),
            handle: self.handle,
        }
    }

    /// [`Swapchain::present`] with a fence, a mode and an id.
    pub fn present_with(
        &self,
        queue: vk::Queue,
        index: u32,
        wait: vk::Semaphore,
        extras: super::maintenance::PresentExtras,
    ) -> Result<Status, String> {
        self.present_handle().present_with(queue, index, wait, extras)
    }
}

/// Cloneable swapchain presentation handle for [`crate::presenter::smooth`].
#[derive(Clone)]
pub(crate) struct PresentHandle {
    loader: ash::khr::swapchain::Device,
    handle: vk::SwapchainKHR,
}

impl PresentHandle {
    pub(crate) fn present_with(
        &self,
        queue: vk::Queue,
        index: u32,
        wait: vk::Semaphore,
        extras: super::maintenance::PresentExtras,
    ) -> Result<Status, String> {
        let swapchains = [self.handle];
        let indices = [index];
        let waits = [wait];
        let fences = [extras.fence.unwrap_or_default()];
        let modes = [extras.mode.unwrap_or_default()];
        let ids = [extras.id.unwrap_or_default()];
        let mut fence_info = vk::SwapchainPresentFenceInfoKHR::default().fences(&fences);
        let mut mode_info = vk::SwapchainPresentModeInfoKHR::default().present_modes(&modes);
        let mut id_info = vk::PresentId2KHR::default().present_ids(&ids);
        let mut present = vk::PresentInfoKHR::default()
            .swapchains(&swapchains)
            .image_indices(&indices)
            .wait_semaphores(&waits);
        // `p_next` by hand, as everywhere here: the fork's `ash` has no `push_next`.
        let mut next: *const std::ffi::c_void = std::ptr::null();
        if extras.fence.is_some() {
            fence_info.p_next = next;
            next = std::ptr::from_ref(&fence_info).cast();
        }
        if extras.mode.is_some() {
            mode_info.p_next = next;
            next = std::ptr::from_ref(&mode_info).cast();
        }
        if extras.id.is_some() {
            id_info.p_next = next;
            next = std::ptr::from_ref(&id_info).cast();
        }
        present.p_next = next;
        // SAFETY: the queue, swapchain and semaphore are the caller's valid
        // handles, and the image index came from this swapchain.
        match unsafe { self.loader.queue_present(queue, &present) } {
            Ok(false) => Ok(Status::Ok),
            Ok(true) => Ok(Status::Suboptimal),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(Status::OutOfDate),
            Err(vk::Result::NOT_READY) => Ok(Status::NotReady),
            Err(e) => Err(format!("vkQueuePresentKHR: {e}")),
        }
    }
}

/// A view of every image in `images`, or the first failure.
fn make_views(
    device: &ash::Device,
    images: &[vk::Image],
    format: vk::Format,
) -> Result<Vec<vk::ImageView>, String> {
    let mut views = Vec::with_capacity(images.len());
    for image in images {
        let info = vk::ImageViewCreateInfo::default()
            .image(*image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            );
        // SAFETY: `image` belongs to the swapchain the caller owns, and the
        // create info borrows nothing.
        match unsafe { device.create_image_view(&info, None) } {
            Ok(view) => views.push(view),
            Err(e) => {
                for view in views {
                    // SAFETY: created above and owned by this call until now.
                    unsafe { device.destroy_image_view(view, None) };
                }
                return Err(format!("vkCreateImageView(swapchain): {e}"));
            }
        }
    }
    Ok(views)
}

impl Drop for Swapchain {
    fn drop(&mut self) {
        // The views first: a view of an image that no longer exists is a
        // dangling handle, and `vkDestroySwapchainKHR` frees the images.
        for view in self.views.drain(..) {
            // SAFETY: created by this object for this swapchain's images.
            unsafe { self.device.destroy_image_view(view, None) };
        }
        if let Some(instance) = self.fse_acquired.take() {
            super::fullscreen::release(&instance, &self.device, self.handle);
        }
        crate::vram_ledger::swapchain_gone(&self.device, self.handle);
        // SAFETY: the swapchain was created by this object and the device
        // outlives it (we hold a clone, so it cannot have been dropped).
        unsafe { self.loader.destroy_swapchain(self.handle, None) };
    }
}
