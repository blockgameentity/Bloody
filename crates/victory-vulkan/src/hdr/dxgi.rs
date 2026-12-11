//! Windows HDR state and luminance from DXGI (`IDXGIOutput6::GetDesc1`).
//!
//! The Linux path reads the connected display's EDID from `/sys/class/drm`.
//! Windows has no sysfs, and its EDID is not the answer anyway: what matters is
//! whether the *OS* has HDR switched on for the output ("Use HDR" in Settings)
//! and the luminance the OS calibrated (`MinLuminance`, `MaxLuminance`,
//! `MaxFullFrameLuminance`, the HDR Calibration app's values). Both arrive in
//! one `DXGI_OUTPUT_DESC1`. This is a query: no D3D12 device, no swapchain, only
//! a DXGI factory (`CreateDXGIFactory1`) enumerated and dropped.
//!
//! [`best_luminance`] is the portable half (fed by a fake descriptor in the
//! tests); [`read_dxgi_hdr_luminance`] is the `cfg(windows)` half that fills
//! the descriptors. Both end in the same [`HdrLuminance`] the EDID path makes.

use super::edid::HdrLuminance;

/// `DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`: an output with HDR10 on.
pub const DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020: i32 = 12;
/// `DXGI_COLOR_SPACE_RGB_STUDIO_G2084_NONE_P2020` (limited-range HDR10).
pub const DXGI_COLOR_SPACE_RGB_STUDIO_G2084_NONE_P2020: i32 = 14;

/// The fields of `DXGI_OUTPUT_DESC1` this module reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutputDesc {
    /// `ColorSpace` (a `DXGI_COLOR_SPACE_TYPE` value).
    pub color_space: i32,
    pub min_luminance: f32,
    pub max_luminance: f32,
    pub max_full_frame_luminance: f32,
    /// `AttachedToDesktop`.
    pub attached: bool,
}

impl OutputDesc {
    /// Whether the OS has HDR10 on for this output.
    pub fn hdr10_active(&self) -> bool {
        self.attached
            && matches!(
                self.color_space,
                DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 | DXGI_COLOR_SPACE_RGB_STUDIO_G2084_NONE_P2020
            )
    }
}

/// The luminance of one output, `None` when HDR is off for it or the numbers are
/// not real (never guessed: a zero or inverted peak is "unknown", like an EDID
/// block without a peak). An unspecified full-frame value falls back to the peak,
/// as the EDID path does for a missing max-FALL byte.
pub fn luminance_of(desc: &OutputDesc) -> Option<HdrLuminance> {
    if !desc.hdr10_active() {
        return None;
    }
    let (min, max) = (desc.min_luminance, desc.max_luminance);
    if !(max.is_finite() && max > 0.0 && min.is_finite() && min >= 0.0 && min < max) {
        return None;
    }
    let full = desc.max_full_frame_luminance;
    let max_frame_avg_nits = if full.is_finite() && full > 0.0 { full.min(max) } else { max };
    Some(HdrLuminance { min_nits: min, max_nits: max, max_frame_avg_nits })
}

/// The brightest HDR output of `outputs` (the EDID path also prefers the highest
/// peak across connected displays).
pub fn best_luminance(outputs: &[OutputDesc]) -> Option<HdrLuminance> {
    outputs.iter().filter_map(luminance_of).fold(None, |best, lum| match best {
        Some(prev) if prev.max_nits >= lum.max_nits => Some(prev),
        _ => Some(lum),
    })
}

/// Every output of every adapter, through DXGI. Empty when DXGI is missing or
/// has nothing attached (a service session, a remote desktop).
#[cfg(windows)]
pub fn enumerate_outputs() -> Vec<OutputDesc> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1, IDXGIOutput6};
    use windows::core::Interface as _;

    let mut out = Vec::new();
    // SAFETY: plain COM calls on objects this function creates and drops; no
    // pointer outlives the call that returns it.
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
            return out;
        };
        let mut adapter_index = 0;
        while let Ok(adapter) = factory.EnumAdapters1(adapter_index) {
            adapter_index += 1;
            let mut output_index = 0;
            while let Ok(output) = adapter.EnumOutputs(output_index) {
                output_index += 1;
                // `IDXGIOutput6` is Windows 10 1703+; an older DXGI has no HDR to report.
                let Ok(output6) = output.cast::<IDXGIOutput6>() else {
                    continue;
                };
                let Ok(desc) = output6.GetDesc1() else {
                    continue;
                };
                out.push(OutputDesc {
                    color_space: desc.ColorSpace.0,
                    min_luminance: desc.MinLuminance,
                    max_luminance: desc.MaxLuminance,
                    max_full_frame_luminance: desc.MaxFullFrameLuminance,
                    attached: desc.AttachedToDesktop.as_bool(),
                });
            }
        }
    }
    out
}

/// Real HDR10 luminance of the best output with Windows HDR switched on.
#[cfg(windows)]
pub fn read_dxgi_hdr_luminance() -> Option<HdrLuminance> {
    best_luminance(&enumerate_outputs())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hdr(max: f32) -> OutputDesc {
        OutputDesc {
            color_space: DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
            min_luminance: 0.005,
            max_luminance: max,
            max_full_frame_luminance: 600.0,
            attached: true,
        }
    }

    #[test]
    fn an_hdr_output_fills_the_same_struct_the_edid_path_does() {
        let lum = luminance_of(&hdr(1000.0)).expect("HDR10 output");
        assert_eq!(lum, HdrLuminance { min_nits: 0.005, max_nits: 1000.0, max_frame_avg_nits: 600.0 });
    }

    #[test]
    fn windows_hdr_off_or_a_detached_output_is_not_hdr() {
        let sdr = OutputDesc { color_space: 0, ..hdr(1000.0) }; // G22_NONE_P709
        assert_eq!(luminance_of(&sdr), None);
        let detached = OutputDesc { attached: false, ..hdr(1000.0) };
        assert_eq!(luminance_of(&detached), None);
    }

    #[test]
    fn luminance_is_never_guessed() {
        assert_eq!(luminance_of(&hdr(0.0)), None, "no peak");
        assert_eq!(luminance_of(&hdr(f32::NAN)), None);
        assert_eq!(luminance_of(&OutputDesc { min_luminance: 2000.0, ..hdr(1000.0) }), None, "inverted range");
        // No full-frame figure: the peak bounds it, as for an EDID without a max-FALL byte.
        let no_fall = OutputDesc { max_full_frame_luminance: 0.0, ..hdr(800.0) };
        assert_eq!(luminance_of(&no_fall).unwrap().max_frame_avg_nits, 800.0);
        // A full-frame figure above the peak is clamped to it.
        let high = OutputDesc { max_full_frame_luminance: 5000.0, ..hdr(800.0) };
        assert_eq!(luminance_of(&high).unwrap().max_frame_avg_nits, 800.0);
    }

    #[test]
    fn the_brightest_hdr_output_wins_and_sdr_ones_are_ignored() {
        let sdr = OutputDesc { color_space: 0, ..hdr(4000.0) };
        let best = best_luminance(&[sdr, hdr(600.0), hdr(1000.0), hdr(800.0)]).unwrap();
        assert_eq!(best.max_nits, 1000.0);
        assert_eq!(best_luminance(&[sdr]), None);
        assert_eq!(best_luminance(&[]), None);
    }

    #[test]
    fn the_studio_range_hdr10_space_counts() {
        let studio = OutputDesc { color_space: DXGI_COLOR_SPACE_RGB_STUDIO_G2084_NONE_P2020, ..hdr(700.0) };
        assert!(studio.hdr10_active());
    }

    /// DXGI answers on any Windows host (also one with no GPU driver, through
    /// the basic adapter); the answer is "no HDR" or real numbers, never a panic.
    #[cfg(windows)]
    #[test]
    fn the_live_dxgi_query_does_not_fault() {
        if let Some(lum) = read_dxgi_hdr_luminance() {
            assert!(lum.max_nits > 0.0 && lum.min_nits < lum.max_nits);
        }
    }
}
