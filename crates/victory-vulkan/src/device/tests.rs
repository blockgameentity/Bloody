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
    assert!(device.queue_family() < 64, "{}", device.queue_family());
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
