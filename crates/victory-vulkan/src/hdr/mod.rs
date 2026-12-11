//! HDR10 display capability probing, EDID luminance parsing, and PQ math.
//!
//! Coordinates H0 (Vulkan surface color space capabilities), H1 (DRM EDID
//! HDR Static Metadata + read-only Wayland `wp_color_manager_v1` global check),
//! and H3 (`VICTORY_HDR` setting / honest `"display has no HDR"` gating).

pub mod dxgi;
pub mod edid;
pub mod pq;

use std::sync::OnceLock;

use parking_lot::RwLock;

use crate::surface::HdrCaps;

pub use edid::{HdrLuminance, parse_edid_hdr_luminance, read_sysfs_hdr_luminance};
pub use pq::{REFERENCE_WHITE_NITS, pq_to_sdr, sdr_to_pq};

/// Honest disabled reason shown when display or swapchain lacks HDR10 support.
pub const DISABLED_REASON_NO_HDR: &str = "display has no HDR";

/// Resolved `VICTORY_HDR` policy (`off`, `auto`, or `on`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdrSetting {
    Off,
    Auto,
    On,
}

impl HdrSetting {
    /// Whether the setting asks to enable HDR when the host supports it.
    pub fn wants_hdr(self) -> bool {
        matches!(self, Self::Auto | Self::On)
    }
}

/// Parses `VICTORY_HDR` environment / settings values cleanly without panicking.
pub fn parse_hdr_setting(value: Option<&str>) -> HdrSetting {
    match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("1" | "on" | "hdr10" | "true") => HdrSetting::On,
        Some("auto") => HdrSetting::Auto,
        _ => HdrSetting::Off,
    }
}

/// Reads `VICTORY_HDR` from the process environment (defaults to [`HdrSetting::Off`]).
pub fn hdr_setting() -> HdrSetting {
    parse_hdr_setting(std::env::var("VICTORY_HDR").ok().as_deref())
}

/// Combined host HDR10 capability from H0 (surface formats) and H1 (EDID luminance
/// and optional read-only Wayland color-management global check).
#[derive(Clone, Debug, PartialEq)]
pub struct HdrCapability {
    pub available: bool,
    pub surface: HdrCaps,
    pub luminance: Option<HdrLuminance>,
    pub wayland_color_mgmt: Option<bool>,
    pub disabled_reason: Option<String>,
}

/// Evaluates whether HDR10 presentation can be enabled given H0 surface caps,
/// H1 EDID luminance, and optional Wayland `wp_color_manager_v1` global presence.
pub fn evaluate_hdr_capability(
    surface: HdrCaps,
    luminance: Option<HdrLuminance>,
    wayland_color_mgmt: Option<bool>,
) -> HdrCapability {
    // Both Vulkan swapchain HDR10 support (H0) and real EDID luminance (H1) must agree.
    // On Wayland, also allow Vulkan-reported surface HDR10 if the driver advertised it
    // directly, while recording whether `wp_color_manager_v1` is in the registry.
    let available = surface.hdr10 && luminance.is_some();
    let disabled_reason = (!available).then(|| DISABLED_REASON_NO_HDR.to_owned());
    HdrCapability {
        available,
        surface,
        luminance,
        wayland_color_mgmt,
        disabled_reason,
    }
}

/// Returns an honest startup SDR fallback notice when saved `auto` (or `on`)
/// starts on a display without HDR10 capability.
pub fn startup_fallback_notice(asked: HdrSetting, cap: &HdrCapability) -> Option<String> {
    if asked.wants_hdr() && !cap.available {
        let why = cap
            .disabled_reason
            .as_deref()
            .unwrap_or(DISABLED_REASON_NO_HDR);
        Some(format!("HDR set to SDR fallback: {why}"))
    } else {
        None
    }
}

/// Decides whether `try_enable_hdr` should report HDR10 enabled with real luminance.
///
/// Only enables when `VICTORY_HDR` asks for HDR (`auto` or `on`), H0 surface
/// supports `HDR10_ST2084_EXT`, and H1 EDID provides real non-guessed luminance.
pub fn resolve_hdr_enable(asked: HdrSetting, cap: &HdrCapability) -> Option<HdrLuminance> {
    if asked.wants_hdr() && cap.available {
        cap.luminance
    } else {
        None
    }
}

/// Read-only Wayland `wp_color_manager_v1` global probe over raw wire protocol.
///
/// Sends `wl_display.get_registry` + `wl_display.sync` and reads `wl_registry.global`
/// events until `wl_callback.done`. Never creates or touches any `wl_surface` or
/// `wp_color_management_surface_v1`.
#[cfg(target_os = "linux")]
pub fn probe_wayland_color_management_stream(
    stream: &mut std::os::unix::net::UnixStream,
) -> Option<bool> {
    use std::io::{Read, Write};
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(100)));
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_millis(100)));

    // wl_display(1)::get_registry(new_id 2) -> opcode 1, size 12
    // wl_display(1)::sync(new_id 3)         -> opcode 0, size 12
    let mut req = [0u8; 24];
    req[0..4].copy_from_slice(&1u32.to_ne_bytes());
    req[4..8].copy_from_slice(&((12u32 << 16) | 1).to_ne_bytes());
    req[8..12].copy_from_slice(&2u32.to_ne_bytes());
    req[12..16].copy_from_slice(&1u32.to_ne_bytes());
    req[16..20].copy_from_slice(&((12u32 << 16) | 0).to_ne_bytes());
    req[20..24].copy_from_slice(&3u32.to_ne_bytes());
    stream.write_all(&req).ok()?;

    let mut found = false;
    let mut header = [0u8; 8];
    let mut payload = Vec::new();

    for _ in 0..512 {
        if stream.read_exact(&mut header).is_err() {
            break;
        }
        let sender = u32::from_ne_bytes(header[0..4].try_into().ok()?);
        let word = u32::from_ne_bytes(header[4..8].try_into().ok()?);
        let size = (word >> 16) as usize;
        let opcode = word & 0xffff;
        if !(8..=4096).contains(&size) {
            break;
        }
        payload.resize(size - 8, 0);
        if !payload.is_empty() && stream.read_exact(&mut payload).is_err() {
            break;
        }
        // wl_registry(2)::global(opcode 0): name:u32, interface_len:u32, str..., version:u32
        if sender == 2 && opcode == 0 && payload.len() >= 12 {
            let str_len = u32::from_ne_bytes(payload[4..8].try_into().ok()?) as usize;
            if str_len > 0 && 8 + str_len <= payload.len() {
                let iface = &payload[8..8 + str_len - 1];
                if iface == b"wp_color_manager_v1" {
                    found = true;
                }
            }
        }
        // wl_callback(3)::done(opcode 0)
        if sender == 3 && opcode == 0 {
            return Some(found);
        }
    }
    Some(found)
}

/// Probes `$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY` read-only for `wp_color_manager_v1`.
/// Returns `None` when not on Wayland or the compositor socket is unreachable.
pub fn probe_wayland_color_management() -> Option<bool> {
    #[cfg(target_os = "linux")]
    {
        let display = std::env::var_os("WAYLAND_DISPLAY")?;
        let display_path = std::path::Path::new(&display);
        let sock_path = if display_path.is_absolute() {
            display_path.to_path_buf()
        } else {
            let runtime = std::env::var_os("XDG_RUNTIME_DIR")?;
            std::path::PathBuf::from(runtime).join(display_path)
        };
        let mut stream = std::os::unix::net::UnixStream::connect(sock_path).ok()?;
        probe_wayland_color_management_stream(&mut stream)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Process-wide HDR capability snapshot updated when a swapchain/surface is probed.
#[derive(Clone, Debug, Default)]
struct HostHdrState {
    surface: Option<HdrCaps>,
    edid_checked: bool,
    edid_luminance: Option<HdrLuminance>,
    wayland_checked: bool,
    wayland_color_mgmt: Option<bool>,
}

fn state_lock() -> &'static RwLock<HostHdrState> {
    static STATE: OnceLock<RwLock<HostHdrState>> = OnceLock::new();
    STATE.get_or_init(|| RwLock::new(HostHdrState::default()))
}

/// Records the H0 surface capabilities observed on the host window surface.
pub fn record_surface_caps(caps: HdrCaps) {
    let mut state = state_lock().write();
    state.surface = Some(caps);
}

/// Real display luminance from the host: the DRM EDID on Linux, DXGI (the OS's own
/// HDR state and calibration) on Windows, `None` elsewhere or when HDR is off.
pub fn read_display_hdr_luminance() -> Option<HdrLuminance> {
    #[cfg(windows)]
    {
        dxgi::read_dxgi_hdr_luminance()
    }
    #[cfg(not(windows))]
    {
        read_sysfs_hdr_luminance()
    }
}

/// Probes and caches H0 + H1 host HDR capability, returning [`HdrCapability`].
pub fn probe_host_capability() -> HdrCapability {
    let mut state = state_lock().write();
    if !state.edid_checked {
        state.edid_luminance = read_display_hdr_luminance();
        state.edid_checked = true;
    }
    if !state.wayland_checked {
        state.wayland_color_mgmt = probe_wayland_color_management();
        state.wayland_checked = true;
    }
    let surface = state.surface.unwrap_or_default();
    evaluate_hdr_capability(surface, state.edid_luminance, state.wayland_color_mgmt)
}

/// Returns real display luminance when `VICTORY_HDR` (`auto`/`on`) is set and H0+H1 agree.
pub fn active_hdr_luminance() -> Option<HdrLuminance> {
    let cap = probe_host_capability();
    let asked = hdr_setting();
    if let Some(notice) = startup_fallback_notice(asked, &cap) {
        tracing::info!("{notice}");
    }
    resolve_hdr_enable(asked, &cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr_setting_parses_auto_on_off() {
        assert_eq!(parse_hdr_setting(None), HdrSetting::Off);
        assert_eq!(parse_hdr_setting(Some("off")), HdrSetting::Off);
        assert_eq!(parse_hdr_setting(Some("0")), HdrSetting::Off);
        assert_eq!(parse_hdr_setting(Some("auto")), HdrSetting::Auto);
        assert_eq!(parse_hdr_setting(Some("AUTO")), HdrSetting::Auto);
        assert_eq!(parse_hdr_setting(Some("on")), HdrSetting::On);
        assert_eq!(parse_hdr_setting(Some("1")), HdrSetting::On);
    }

    #[test]
    fn capability_requires_both_h0_and_h1_and_reports_honest_reason() {
        let lum = Some(HdrLuminance {
            min_nits: 0.01,
            max_nits: 800.0,
            max_frame_avg_nits: 400.0,
        });
        let sdr_cap = evaluate_hdr_capability(HdrCaps::default(), lum, Some(false));
        assert!(!sdr_cap.available);
        assert_eq!(sdr_cap.disabled_reason.as_deref(), Some("display has no HDR"));

        let no_edid = evaluate_hdr_capability(
            HdrCaps {
                hdr10: true,
                linear: false,
            },
            None,
            Some(true),
        );
        assert!(!no_edid.available);
        assert_eq!(no_edid.disabled_reason.as_deref(), Some("display has no HDR"));

        let hdr_ready = evaluate_hdr_capability(
            HdrCaps {
                hdr10: true,
                linear: true,
            },
            lum,
            Some(true),
        );
        assert!(hdr_ready.available);
        assert_eq!(hdr_ready.disabled_reason, None);
        assert_eq!(resolve_hdr_enable(HdrSetting::Off, &hdr_ready), None);
        assert_eq!(resolve_hdr_enable(HdrSetting::Auto, &hdr_ready), lum);
        assert_eq!(resolve_hdr_enable(HdrSetting::On, &hdr_ready), lum);
    }

    #[test]
    fn auto_on_sdr_display_produces_fallback_notice() {
        let sdr = evaluate_hdr_capability(HdrCaps::default(), None, None);
        assert!(startup_fallback_notice(HdrSetting::Off, &sdr).is_none());
        let notice = startup_fallback_notice(HdrSetting::Auto, &sdr)
            .expect("auto on SDR display must emit fallback notice");
        assert!(notice.contains("display has no HDR"), "{notice}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn wayland_registry_probe_reads_wp_color_manager_without_surface() {
        use std::io::{Read, Write};
        use std::os::unix::net::UnixStream;

        let (mut client, mut server) = UnixStream::pair().unwrap();
        let handle = std::thread::spawn(move || {
            let mut req = [0u8; 24];
            server.read_exact(&mut req).unwrap();
            // Send wl_registry::global for "wp_color_manager_v1" (len=20 incl NUL, padded to 20)
            let iface = b"wp_color_manager_v1\0";
            let size = (8 + 8 + iface.len() + 4) as u32;
            let mut msg = Vec::new();
            msg.extend_from_slice(&2u32.to_ne_bytes());
            msg.extend_from_slice(&((size << 16) | 0).to_ne_bytes());
            msg.extend_from_slice(&42u32.to_ne_bytes());
            msg.extend_from_slice(&(iface.len() as u32).to_ne_bytes());
            msg.extend_from_slice(iface);
            msg.extend_from_slice(&1u32.to_ne_bytes());
            // Send wl_callback(3)::done(0)
            msg.extend_from_slice(&3u32.to_ne_bytes());
            msg.extend_from_slice(&((12u32 << 16) | 0).to_ne_bytes());
            msg.extend_from_slice(&0u32.to_ne_bytes());
            server.write_all(&msg).unwrap();
        });

        assert_eq!(
            probe_wayland_color_management_stream(&mut client),
            Some(true)
        );
        handle.join().unwrap();
    }
}
