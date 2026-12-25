//! The device tests. They skip cleanly on a machine with no driver.

use ash::vk;

use super::create;

/// One Vulkan device at a time: some ICDs are not safe to create and destroy
/// instance-level objects with from several threads at once, and these tests
/// all drive the same loader.
fn serial() -> parking_lot::MutexGuard<'static, ()> {
    // `parking_lot`, so a test that fails with the lock held leaves the next
    // one a usable lock rather than a poison error (AGENTS.md).
    static LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    LOCK.lock()
}

/// The preference order: a discrete GPU wins, an integrated one is second,
/// and a CPU adapter is a last resort rather than a failure.
///
/// This is the ordering a desktop with an iGPU depends on: enumerating in
/// order and taking the first usable adapter takes the iGPU, which is the
/// wrong GPU for a console title.
#[test]
fn the_preference_order_puts_a_discrete_gpu_first() {
    use ash::vk::PhysicalDeviceType as Kind;
    let order = [
        Kind::DISCRETE_GPU,
        Kind::INTEGRATED_GPU,
        Kind::VIRTUAL_GPU,
        Kind::CPU,
        Kind::OTHER,
    ];
    let ranks: Vec<u8> = order.iter().copied().map(super::adapter::rank_of).collect();
    assert_eq!(ranks, vec![0, 1, 2, 3, 4], "the rank order");
    // Strictly increasing, so no two kinds are tied and the choice is total.
    assert!(ranks.windows(2).all(|w| w[0] < w[1]), "no ties");
}
#[test]
fn no_adapter_is_not_an_error() {
    let _serial = serial();
    if crate::loader::entry().is_ok() {
        return; // a driver here: this test is about the machine with none
    }
    match create(c"victory test", &[]) {
        Ok(None) => {}
        Ok(Some(_)) => panic!("a device appeared with no loader installed"),
        Err(e) => panic!("no loader must be an answer, not an error: {e}"),
    }
}

#[test]
fn a_device_is_created_and_dropped() {
    let _serial = serial();
    let Ok(Some(device)) = create(c"victory test", &[]) else {
        return; // no loader or no adapter here
    };
    assert_ne!(device.physical(), vk::PhysicalDevice::null());
    assert_ne!(device.queue(), vk::Queue::null());
    assert_ne!(device.transfer_queue(), vk::Queue::null());
    assert_ne!(device.compute_queue(), vk::Queue::null());
    assert_eq!(device.graphics_family(), device.queue_family());
    assert!(device.queue_family() < 64, "{}", device.queue_family());
    assert!(device.transfer_family() < 64, "{}", device.transfer_family());
    assert!(device.compute_family() < 64, "{}", device.compute_family());
    // Dropping closes the device and the instance behind it; a second
    // creation proves the instance is reusable afterwards.
    drop(device);
    match create(c"victory test", &[]) {
        Ok(_) => {}
        Err(e) => panic!("a second device failed after a clean drop: {e}"),
    }
}

/// What the migration plan needs is on wherever a driver offers it: a device
/// that reports a group as enabled also describes it so, and the
/// `extended_dynamic_state3` count is the number of bits that were enabled.
#[test]
fn the_dynamic_state_groups_are_recorded_and_described() {
    let _serial = serial();
    let Ok(Some(device)) = create(c"victory test", &[]) else {
        return;
    };
    let e = device.extensions;
    let text = e.describe();
    assert!(text.contains(&format!("extended_dynamic_state3={}/10", e.eds3.count())));
    assert_eq!(text.contains("shader_object=yes"), e.shader_object);
    assert_eq!(
        text.contains("graphics_pipeline_library=yes"),
        e.graphics_pipeline_library
    );
    // A fast link is only offered on a device that has libraries.
    assert!(!e.gpl_fast_linking || e.graphics_pipeline_library);
    // `vkCmdSetDepthClipEnableEXT` needs the feature behind it as well.
    assert!(!e.eds3.depth_clip_enable || e.depth_clip_enable);
}

#[test]
fn transfer_plan_prefers_dedicated_family_then_second_graphics_queue() {
    use super::queue::{TransferPlan, transfer_plan};
    let qf = |flags: vk::QueueFlags, count: u32| {
        vk::QueueFamilyProperties::default()
            .queue_flags(flags)
            .queue_count(count)
    };
    let all = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
    let compute = vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
    let transfer_only = vk::QueueFlags::TRANSFER;

    // Adapter with dedicated DMA transfer family (e.g. RTX 4090)
    let rtx = [qf(all, 16), qf(transfer_only, 2), qf(compute, 8)];
    assert_eq!(
        transfer_plan(&rtx, 0),
        Some(TransferPlan {
            family: 1,
            queue_index: 0,
            dedicated_family: true,
        })
    );

    // Adapter without dedicated transfer family, but >= 2 graphics queues
    let dual = [qf(all, 4), qf(compute, 2)];
    assert_eq!(
        transfer_plan(&dual, 0),
        Some(TransferPlan {
            family: 0,
            queue_index: 1,
            dedicated_family: false,
        })
    );

    // Single-queue adapter
    let single = [qf(all, 1)];
    assert_eq!(transfer_plan(&single, 0), None);
}

#[test]
fn transfer_sync_tracks_pending_uploads_lock_free() {
    use std::sync::atomic::Ordering;
    use ash::vk::Handle as _;
    let sync = super::queue::TransferSync::default();
    sync.semaphore.store(0x1234, Ordering::Release);
    sync.submitted.fetch_max(3, Ordering::Release);
    assert_eq!(sync.submitted.load(Ordering::Acquire), 3);
    assert_eq!(sync.waited.load(Ordering::Acquire), 0);
    sync.waited.fetch_max(3, Ordering::Release);
    assert_eq!(sync.waited.load(Ordering::Acquire), 3);
    assert_eq!(
        vk::Semaphore::from_raw(sync.semaphore.load(Ordering::Acquire)).as_raw(),
        0x1234
    );
}

#[test]
fn compute_plan_prefers_dedicated_family_then_second_graphics_queue() {
    use super::queue::{ComputePlan, TransferPlan, compute_plan, resolve_compute_plan, transfer_plan};
    let qf = |flags: vk::QueueFlags, count: u32| {
        vk::QueueFamilyProperties::default()
            .queue_flags(flags)
            .queue_count(count)
    };
    let all = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
    let compute = vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
    let transfer_only = vk::QueueFlags::TRANSFER;

    // RTX 4090 layout: family 0 graphics, family 1 transfer, family 2 dedicated compute.
    let rtx = [qf(all, 16), qf(transfer_only, 2), qf(compute, 8)];
    let rtx_xfer = transfer_plan(&rtx, 0);
    assert_eq!(
        compute_plan(&rtx, 0),
        Some(ComputePlan {
            family: 2,
            queue_index: 0,
            dedicated_family: true,
        })
    );
    assert_eq!(
        resolve_compute_plan(&rtx, 0, rtx_xfer),
        Some(ComputePlan {
            family: 2,
            queue_index: 0,
            dedicated_family: true,
        })
    );

    // No dedicated compute family, dedicated transfer family, >= 2 graphics queues.
    let dual = [qf(all, 4), qf(transfer_only, 2)];
    let dual_xfer = transfer_plan(&dual, 0);
    assert_eq!(
        compute_plan(&dual, 0),
        Some(ComputePlan {
            family: 0,
            queue_index: 1,
            dedicated_family: false,
        })
    );
    assert_eq!(
        resolve_compute_plan(&dual, 0, dual_xfer),
        Some(ComputePlan {
            family: 0,
            queue_index: 1,
            dedicated_family: false,
        })
    );

    // Single family with 3 queues: transfer takes index 1, compute gets index 2.
    let shared3 = [qf(all, 3)];
    let xfer_on_gfx = Some(TransferPlan {
        family: 0,
        queue_index: 1,
        dedicated_family: false,
    });
    assert_eq!(
        resolve_compute_plan(&shared3, 0, xfer_on_gfx),
        Some(ComputePlan {
            family: 0,
            queue_index: 2,
            dedicated_family: false,
        })
    );

    // Single family with 2 queues: transfer takes index 1, compute shares primary (None).
    let shared2 = [qf(all, 2)];
    assert_eq!(resolve_compute_plan(&shared2, 0, xfer_on_gfx), None);

    // Single-queue adapter: fallback to primary (None).
    let single = [qf(all, 1)];
    assert_eq!(compute_plan(&single, 0), None);
    assert_eq!(resolve_compute_plan(&single, 0, None), None);
}

#[test]
fn the_compute_queue_waits_once_for_each_newest_image_work_of_the_primary_queue() {
    let sync = super::queue::TransferSync::default();
    assert!(sync.primary_pending().is_empty());
    sync.note_primary(0xa, 3);
    sync.note_primary(0xb, 7);
    sync.note_primary(0xa, 5);
    sync.note_primary(0xa, 4); // noted late by another thread: the newest stays
    let first = sync.primary_pending();
    assert_eq!(first.as_slice(), [(0xa, 5), (0xb, 7)]);
    // Work noted between the submit's look and its mark is still pending after it.
    sync.note_primary(0xb, 8);
    sync.primary_waited(&first);
    assert_eq!(sync.primary_pending().as_slice(), [(0xb, 8)]);
}
