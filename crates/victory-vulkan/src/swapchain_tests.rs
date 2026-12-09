//! The swapchain policy. No driver needed: every function here is pure.

use ash::vk;

use crate::swapchain::*;

fn format(f: vk::Format) -> vk::SurfaceFormatKHR {
    vk::SurfaceFormatKHR {
        format: f,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    }
}

#[test]
fn srgb_bgra_wins_when_offered() {
    let available = [
        format(vk::Format::R8G8B8A8_UNORM),
        format(vk::Format::B8G8R8A8_SRGB),
    ];
    assert_eq!(choose_format(&available).format, vk::Format::B8G8R8A8_SRGB);
}

#[test]
fn srgb_rgba_is_the_fallback() {
    let available = [
        format(vk::Format::B8G8R8A8_UNORM),
        format(vk::Format::R8G8B8A8_SRGB),
    ];
    assert_eq!(choose_format(&available).format, vk::Format::R8G8B8A8_SRGB);
}

#[test]
fn undefined_means_any_and_gets_the_preferred() {
    let available = [vk::SurfaceFormatKHR {
        format: vk::Format::UNDEFINED,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    }];
    assert_eq!(choose_format(&available).format, vk::Format::B8G8R8A8_SRGB);
}

#[test]
fn an_empty_list_still_answers() {
    assert_eq!(choose_format(&[]).format, vk::Format::B8G8R8A8_SRGB);
}

#[test]
fn an_unknown_format_list_falls_back_to_the_first_entry() {
    let available = [format(vk::Format::A2B10G10R10_UNORM_PACK32)];
    assert_eq!(
        choose_format(&available).format,
        vk::Format::A2B10G10R10_UNORM_PACK32
    );
}

/// Runs `f` with `VICTORY_PRESENT` set to `value`.
///
/// The mode choice reads the environment, so a test that sets it must not run
/// beside one that does not: nextest gives every test its own process, but
/// `cargo test` does not, and a flaky ordering here would be a test that
/// passes on one runner and fails on another.
fn with_present(value: Option<&str>, f: impl FnOnce()) {
    // `parking_lot`: a previous test failing with it held leaves it usable,
    // and there is no poison to recover from (AGENTS.md).
    static LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    let _guard = LOCK.lock();
    let previous = std::env::var_os("VICTORY_PRESENT");
    match value {
        // SAFETY: the lock is held, so no other test in this process is
        // reading or writing the variable concurrently.
        Some(v) => unsafe { std::env::set_var("VICTORY_PRESENT", v) },
        // SAFETY: as above.
        None => unsafe { std::env::remove_var("VICTORY_PRESENT") },
    }
    f();
    // SAFETY: as above; restore whatever this process started with.
    unsafe {
        match previous {
            Some(v) => std::env::set_var("VICTORY_PRESENT", v),
            None => std::env::remove_var("VICTORY_PRESENT"),
        }
    }
}

#[test]
fn mailbox_is_preferred_over_fifo_by_default() {
    // The default is uncapped since b2398c72 (IMMEDIATE, MAILBOX, FIFO);
    // v-sync is `VICTORY_PRESENT=fifo` or `VICTORY_VSYNC=1`.
    with_present(None, || {
        let available = [vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::FIFO];
        assert_eq!(choose_present_mode(&available), vk::PresentModeKHR::MAILBOX);
    });
}

#[test]
fn fifo_when_asked() {
    with_present(Some("fifo"), || {
        let available = [vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::FIFO];
        assert_eq!(choose_present_mode(&available), vk::PresentModeKHR::FIFO);
    });
}

#[test]
fn immediate_is_first_then_mailbox() {
    with_present(None, || {
        assert_eq!(
            choose_present_mode(&[vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX]),
            vk::PresentModeKHR::IMMEDIATE
        );
        assert_eq!(
            choose_present_mode(&[vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::FIFO]),
            vk::PresentModeKHR::MAILBOX
        );
        assert_eq!(
            choose_present_mode(&[vk::PresentModeKHR::IMMEDIATE]),
            vk::PresentModeKHR::IMMEDIATE
        );
    });
}

#[test]
fn an_empty_mode_list_is_fifo() {
    with_present(None, || {
        assert_eq!(choose_present_mode(&[]), vk::PresentModeKHR::FIFO);
    });
}

/// `VICTORY_PRESENT=vsync-off` is what lifts the 60 fps cap that `FIFO`
/// imposes, so it must pick an uncapped mode whenever the surface offers one.
#[test]
fn vsync_off_lifts_the_cap() {
    with_present(Some("vsync-off"), || {
        let available = [vk::PresentModeKHR::FIFO, vk::PresentModeKHR::MAILBOX];
        assert_eq!(
            choose_present_mode(&available),
            vk::PresentModeKHR::MAILBOX,
            "mailbox is uncapped and cannot tear, so it is the first choice"
        );
        assert_eq!(
            choose_present_mode(&[vk::PresentModeKHR::FIFO, vk::PresentModeKHR::IMMEDIATE]),
            vk::PresentModeKHR::IMMEDIATE,
            "immediate is the only uncapped mode offered"
        );
        // A surface that offers nothing else still gets FIFO, because the
        // specification guarantees it exists and a swapchain must be made.
        assert_eq!(
            choose_present_mode(&[vk::PresentModeKHR::FIFO]),
            vk::PresentModeKHR::FIFO
        );
    });
}

/// `immediate` is asked for by name when tearing is acceptable.
#[test]
fn immediate_can_be_asked_for() {
    with_present(Some("immediate"), || {
        let available = [vk::PresentModeKHR::FIFO, vk::PresentModeKHR::MAILBOX];
        assert_eq!(
            choose_present_mode(&available),
            vk::PresentModeKHR::MAILBOX,
            "no immediate on this surface, so the next uncapped one"
        );
    });
}

/// `vsync-off` with a surface that offers no uncapped mode must still return
/// FIFO: the swapchain has to be created, and the specification guarantees
/// FIFO exists even when the driver did not list it.
#[test]
fn vsync_off_falls_back_to_fifo_when_nothing_is_uncapped() {
    with_present(Some("vsync-off"), || {
        assert_eq!(
            choose_present_mode(&[vk::PresentModeKHR::FIFO]),
            vk::PresentModeKHR::FIFO
        );
        assert_eq!(choose_present_mode(&[]), vk::PresentModeKHR::FIFO);
    });
}

/// An unrecognised value must not unlock anything: a typo should leave the
/// title in the mode it expects, not silently uncap and tear.
#[test]
fn an_unknown_mode_stays_on_vsync() {
    with_present(Some("mialbox"), || {
        let available = [vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::FIFO];
        assert_eq!(choose_present_mode(&available), vk::PresentModeKHR::FIFO);
    });
}

#[test]
fn image_count_is_min_plus_one_and_at_least_two() {
    assert_eq!(image_count(2, 8), 3);
    assert_eq!(image_count(1, 8), 2);
    assert_eq!(image_count(0, 8), 2);
}

#[test]
fn image_count_respects_the_maximum() {
    assert_eq!(image_count(3, 3), 3);
    assert_eq!(image_count(3, 0), 4);
}

#[test]
fn opaque_alpha_wins() {
    let both = vk::CompositeAlphaFlagsKHR::OPAQUE | vk::CompositeAlphaFlagsKHR::INHERIT;
    assert_eq!(composite_alpha(both), vk::CompositeAlphaFlagsKHR::OPAQUE);
}

#[test]
fn alpha_falls_back_to_a_single_supported_bit() {
    let available =
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED | vk::CompositeAlphaFlagsKHR::INHERIT;
    assert_eq!(
        composite_alpha(available),
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED
    );
}

#[test]
fn a_minimised_window_keeps_the_minimum_extent() {
    let min = vk::Extent2D {
        width: 16,
        height: 16,
    };
    assert_eq!(enclosing_extent(0, 0, min, vk::Extent2D::default()), min);
}

#[test]
fn the_extent_clamps_to_the_surface_maximum() {
    let min = vk::Extent2D {
        width: 1,
        height: 1,
    };
    let max = vk::Extent2D {
        width: 1920,
        height: 1080,
    };
    assert_eq!(
        enclosing_extent(4000, 3000, min, max),
        vk::Extent2D {
            width: 1920,
            height: 1080
        }
    );
    assert_eq!(
        enclosing_extent(800, 600, min, max),
        vk::Extent2D {
            width: 800,
            height: 600
        }
    );
}

#[test]
fn an_unbounded_surface_accepts_the_window_size() {
    let min = vk::Extent2D {
        width: 1,
        height: 1,
    };
    assert_eq!(
        enclosing_extent(2560, 1440, min, vk::Extent2D::default()),
        vk::Extent2D {
            width: 2560,
            height: 1440
        }
    );
}
