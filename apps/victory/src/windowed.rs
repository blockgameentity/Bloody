//! `victory run` with a window: the title's frames shown in it.
//!
//! The title's `Present` has no swapchain (`victory_gpu::window`), so this is
//! the host side of it: a [`victory_gpu::window::Sink`] that makes a Vulkan
//! presenter on the window's surface the first time a frame arrives, and blits
//! every present into it. The window itself is `victory_window::title`'s, opened
//! on the main thread while the title runs on its own.

use std::sync::Arc;

use parking_lot::Mutex;
use victory_gpu::window::Sink;
use victory_vulkan::device::Device;
use victory_vulkan::presenter::{Presenter, Source};
use victory_vulkan::surface::Surface;
use victory_window::title;

/// Whether this run was asked to open a window: not under `VICTORY_HEADLESS`
/// (which `victory-soak` sets unless it is given `--window`).
pub fn requested() -> bool {
    !victory_window::headless()
}

/// Presents the title's frames into the title's window.
pub struct WindowSink {
    presenter: Mutex<Option<Presenter>>,
    /// Consecutive failures: a presenter that keeps failing is dropped and the
    /// run goes on without a picture rather than logging every frame.
    failures: std::sync::atomic::AtomicU32,
    /// `VICTORY_PRESENT_SWITCH=<s>:<mode>,...`: present modes to switch to, from
    /// the first presented frame (the hand a soak has).
    switches: Mutex<Vec<(std::time::Duration, victory_vulkan::PresentMode)>>,
    first: Mutex<Option<std::time::Instant>>,
    last_frame: Mutex<Option<std::time::Instant>>,
    pads: Arc<Option<victory_input::Devices>>,
    /// Lazily-built glyph atlas for the 2D overlay (Rule 2: `None` while hidden).
    atlas: Mutex<Option<victory_vulkan::overlay::GlyphAtlas>>,
}

impl WindowSink {
    pub fn new(pads: Arc<Option<victory_input::Devices>>) -> WindowSink {
        WindowSink {
            presenter: Mutex::new(None),
            failures: 0.into(),
            switches: Mutex::new(switch_script()),
            first: Mutex::new(None),
            last_frame: Mutex::new(None),
            pads,
            atlas: Mutex::new(None),
        }
    }

    fn open(device: &Arc<Device>) -> Result<Presenter, String> {
        let shared = title::shared();
        let handles = shared.handles().ok_or("the window is not open yet")?;
        let surface = Surface::new(device, handles.display, handles.window)?;
        let (width, height) = shared.size();
        let presenter =
            Presenter::open_window(Arc::clone(device), surface, width.max(1), height.max(1))?;
        tracing::info!(
            width,
            height,
            mode = %presenter.stats.mode,
            format = ?presenter.format().format,
            "the title's frames go to the window"
        );
        Ok(presenter)
    }
}

impl Sink for WindowSink {
    fn present(&self, device: &Arc<Device>, source: Source, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        crate::thread_roles::render();
        let mut slot = self.presenter.lock();
        if slot.is_none() {
            match WindowSink::open(device) {
                Ok(presenter) => *slot = Some(presenter),
                Err(why) => {
                    // Before the window maps this is expected, a few frames at
                    // most; a refusal that lasts is worth one line.
                    if frame % 600 == 1 {
                        tracing::warn!(frame, %why, "no window to present into");
                    }
                    return;
                }
            }
        }
        let Some(presenter) = slot.as_mut() else {
            return;
        };
        let began = *self
            .first
            .lock()
            .get_or_insert_with(std::time::Instant::now);
        {
            let mut script = self.switches.lock();
            while script.first().is_some_and(|(at, _)| began.elapsed() >= *at) {
                let (_, mode) = script.remove(0);
                let took = std::time::Instant::now();
                match presenter.set_present_mode(mode) {
                    Ok(how) => tracing::info!(
                        ?mode,
                        ?how,
                        took_ms = took.elapsed().as_secs_f64() * 1000.0,
                        "present mode switched (VICTORY_PRESENT_SWITCH)"
                    ),
                    Err(why) => tracing::warn!(?mode, %why, "present mode not switched"),
                }
            }
        }
        let now = std::time::Instant::now();
        let dt_ms = {
            let mut last = self.last_frame.lock();
            let dt = last
                .map(|prev| now.saturating_duration_since(prev).as_secs_f64() * 1000.0)
                .unwrap_or(0.0);
            *last = Some(now);
            dt
        };
        let held_keys = title::shared().held_keys();
        let cursor_pos = title::shared().cursor_position();
        let left_click = title::shared().take_left_click();
        let (pad_count, pad_buttons, pad_left, pad_right, pad_triggers, pad_name) = match self.pads.as_ref() {
            Some(devices) => {
                let pads = devices.pads();
                let name = devices.first_gamepad_identity();
                let mut buttons = 0u32;
                let (mut lx, mut ly, mut rx, mut ry) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let (mut lt, mut rt) = (0.0f32, 0.0f32);
                for p in &pads {
                    buttons |= u32::from(p.buttons);
                    let plx = f32::from(p.left.0) / 32767.0;
                    let ply = f32::from(p.left.1) / 32767.0;
                    let prx = f32::from(p.right.0) / 32767.0;
                    let pry = f32::from(p.right.1) / 32767.0;
                    if plx.abs() > lx.abs() { lx = plx; }
                    if ply.abs() > ly.abs() { ly = ply; }
                    if prx.abs() > rx.abs() { rx = prx; }
                    if pry.abs() > ry.abs() { ry = pry; }
                    lt = lt.max(f32::from(p.left_trigger) / 255.0);
                    rt = rt.max(f32::from(p.right_trigger) / 255.0);
                }
                (pads.len(), buttons, (lx, ly), (rx, ry), (lt, rt), name)
            }
            None => (0, 0, (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), None),
        };
        crate::audio_ux::note_window_focus(title::shared().focused());
        crate::ux_runtime::note_connected_pad(pad_name.as_ref().map(|(n, v)| (n.as_str(), *v)));
        crate::ux_runtime::on_frame(
            presenter,
            dt_ms,
            &held_keys,
            cursor_pos,
            left_click,
            pad_count,
            pad_buttons,
            pad_left,
            pad_right,
            pad_triggers,
        );

        let win_size = title::shared().size();
        let (mx, my) = title::shared().take_mouse_motion();
        if mx != 0.0 || my != 0.0 {
            victory_vulkan::frame_warp::push_mouse_motion(mx, my);
        }
        let _budget = victory_gpu::counters::time(victory_gpu::counters::Stage::Present);
        let test_spike = overlay_test_enabled();
        let presented = if test_spike {
            let mut atlas_slot = self.atlas.lock();
            let atlas = atlas_slot.get_or_insert_with(load_overlay_atlas);
            let list = victory_vulkan::overlay::OverlayDrawList::test_spike(atlas, win_size);
            presenter.present_image_with_overlay(source, win_size, Some(&list), Some(atlas))
        } else if victory_vulkan::overlay::has_provider() {
            let mut atlas_slot = self.atlas.lock();
            let atlas = atlas_slot.get_or_insert_with(load_overlay_atlas);
            if let Some(list) = victory_vulkan::overlay::build_from_provider(atlas, win_size) {
                presenter.present_image_with_overlay(source, win_size, Some(&list), Some(atlas))
            } else {
                presenter.present_image_with_overlay(source, win_size, None, None)
            }
        } else {
            // Rule 2: zero allocations, zero atlas init, zero GPU work when hidden.
            presenter.present_image_with_overlay(source, win_size, None, None)
        };
        match presented {
            Ok(_) => self.failures.store(0, Relaxed),
            Err(why) => {
                let failed = self.failures.fetch_add(1, Relaxed) + 1;
                if failed == 1 || failed % 600 == 0 {
                    tracing::warn!(frame, failed, %why, "a frame could not be presented to the window");
                }
            }
        }
    }
}

/// The title's thread, and what it returned.
pub type Main = std::thread::JoinHandle<anyhow::Result<u32>>;

/// How a hosted run ended.
pub enum Hosted {
    /// The title finished (or died) while the window was open.
    Done(std::thread::Result<anyhow::Result<u32>>),
    /// The window's close button was pressed first.
    Closed,
    /// There was no window to be had: the title is handed back, still running.
    Unavailable(Main, String),
}

/// The host's input for the title's GameInput: gamepads from `victory-input`
/// (gilrs), keys from the window's own events while it has focus.
struct HostInput {
    pads: Arc<Option<victory_input::Devices>>,
}

impl victory_hle::modules::gameinput::Live for HostInput {
    fn pads(&self) -> Vec<victory_hle::modules::gameinput::HostPad> {
        let Some(devices) = self.pads.as_ref() else {
            return Vec::new();
        };
        devices
            .pads()
            .into_iter()
            .map(|p| victory_hle::modules::gameinput::HostPad {
                buttons: p.buttons,
                left: p.left,
                right: p.right,
                left_trigger: p.left_trigger,
                right_trigger: p.right_trigger,
            })
            .collect()
    }

    fn keys(&self) -> Vec<(u32, u8)> {
        title::shared().held_keys()
    }
}

/// Everything the title reads from the host that a window provides: installed
/// before the title starts, because its GameInput chooses its source once, at
/// the first call. (`VICTORY_PAD` set keeps the scripted pad regardless.)
pub fn prepare() {
    let pads = Arc::new(match victory_input::Devices::gamepads_only() {
        Ok(devices) => Some(devices),
        Err(why) => {
            tracing::warn!(%why, "no gamepad system: the keyboard is the only input");
            None
        }
    });
    crate::ux_runtime::init();
    victory_gpu::window::install(Box::new(WindowSink::new(Arc::clone(&pads))));
    victory_hle::modules::gameinput::install_live(Box::new(HostInput { pads }));
}

/// Runs the window's event loop on this (the main) thread until the title
/// ends or the window is closed, with the title's frames going into it.
pub fn host(main: Main) -> Hosted {
    crate::thread_roles::present();
    let slot = Arc::new(Mutex::new(Some(main)));
    let taken = Arc::clone(&slot);
    let options = title::Options {
        output: victory_core::output::asked(),
        ..title::Options::default()
    };
    let hosted = title::host(options, move || {
        taken.lock().take().map(|m| m.join())
    });
    match hosted {
        Ok(title::Outcome::Finished(Some(joined))) => Hosted::Done(joined),
        Ok(title::Outcome::Finished(None)) | Ok(title::Outcome::Closed) => Hosted::Closed,
        Err(why) => match slot.lock().take() {
            Some(main) => Hosted::Unavailable(main, why),
            None => {
                eprintln!("the window's event loop failed: {why}");
                Hosted::Closed
            }
        },
    }
}

/// `VICTORY_OVERLAY_TEST=1`: draws the Step 1 spike overlay on windowed frames.
fn overlay_test_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_OVERLAY_TEST").as_deref() == Ok("1"))
}

fn load_overlay_atlas() -> victory_vulkan::overlay::GlyphAtlas {
    let local = crate::ui_sprites::install();
    if local > 0 {
        tracing::info!("overlay: {local} local ui-glyph overrides");
    }
    crate::ui_font::load_overlay_atlas()
}

/// `VICTORY_PRESENT_SWITCH`: `<seconds>:<fifo|mailbox|immediate|latest>,...`.
fn switch_script() -> Vec<(std::time::Duration, victory_vulkan::PresentMode)> {
    let Ok(text) = std::env::var("VICTORY_PRESENT_SWITCH") else {
        return Vec::new();
    };
    let mut out: Vec<_> = text
        .split(',')
        .filter_map(|entry| {
            let (at, mode) = entry.trim().split_once(':')?;
            let at = std::time::Duration::try_from_secs_f64(at.trim().parse().ok()?).ok()?;
            Some((at, victory_vulkan::swapchain::parse_mode(mode)?))
        })
        .collect();
    out.sort_by_key(|(at, _)| *at);
    out
}
