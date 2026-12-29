//! NVIDIA Streamline Reflex 2 / Latewarp (Frame Warp) C ABI (`sl_latewarp.h` &
//! `sl_reflex.h` camera prediction extensions).
//!
//! Kept separate from `abi.rs` so `abi.rs` stays untouched below the line cap.
//! No NVIDIA headers or binaries are shipped; Streamline plugins are probed
//! dynamically at runtime when installed on the host.
#![allow(dead_code)]

use super::abi::{BaseStructure, FrameToken, StructType, ViewportHandle};

const fn guid(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> StructType {
    StructType {
        data1,
        data2,
        data3,
        data4,
    }
}

/// `sl::kFeatureLatewarp` (`FEATURE_LATEWARP = 6`).
pub const FEATURE_LATEWARP: u32 = 6;

/// `sl::LatewarpOptions` structure GUID.
pub const LATEWARP_OPTIONS: StructType = guid(
    0x37a2_6e88,
    0x4121,
    0x4f7d,
    [0x9e, 0x3b, 0x71, 0x2a, 0x62, 0x45, 0x91, 0x0c],
);

/// `sl::ReflexCameraData` structure GUID (current frame camera pose fed to Reflex 2).
pub const REFLEX_CAMERA_DATA: StructType = guid(
    0x8b4c_2150,
    0x9d17,
    0x4b42,
    [0xa8, 0x11, 0x54, 0x72, 0x9c, 0x04, 0x31, 0x6b],
);

/// `sl::ReflexPredictedCameraData` structure GUID (scanout-predicted pose from Reflex 2).
pub const REFLEX_PREDICTED_CAMERA_DATA: StructType = guid(
    0x5d19_7a42,
    0x6e83,
    0x4c19,
    [0x82, 0x4f, 0x19, 0x3a, 0xb8, 0x70, 0x2c, 0xe4],
);

/// `sl::LatewarpOptions` (version 1).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LatewarpOptions {
    pub base: BaseStructure,
    pub latewarp_active: u8,
    pub _pad0: [u8; 3],
    pub max_warp_angle_deg: f32,
    pub flags: u32,
    pub _pad1: u32,
}

impl Default for LatewarpOptions {
    fn default() -> Self {
        Self {
            base: BaseStructure::new(LATEWARP_OPTIONS, 1),
            latewarp_active: 0,
            _pad0: [0; 3],
            max_warp_angle_deg: 12.0,
            flags: 0,
            _pad1: 0,
        }
    }
}

/// `sl::ReflexCameraData` (version 1): world-to-view and projection matrices
/// recorded at simulation/render time for Latewarp reprojection.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ReflexCameraData {
    pub base: BaseStructure,
    pub world_to_view: [[f32; 4]; 4],
    pub view_to_clip: [[f32; 4]; 4],
    pub prev_rendered_world_to_view: [[f32; 4]; 4],
    pub prev_rendered_view_to_clip: [[f32; 4]; 4],
}

impl Default for ReflexCameraData {
    fn default() -> Self {
        let id = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        Self {
            base: BaseStructure::new(REFLEX_CAMERA_DATA, 1),
            world_to_view: id,
            view_to_clip: id,
            prev_rendered_world_to_view: id,
            prev_rendered_view_to_clip: id,
        }
    }
}

/// `sl::ReflexPredictedCameraData` (version 1): predicted pose at display scanout.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ReflexPredictedCameraData {
    pub base: BaseStructure,
    pub predicted_world_to_view: [[f32; 4]; 4],
    pub predicted_view_to_clip: [[f32; 4]; 4],
    pub prediction_horizon_us: u64,
}

impl Default for ReflexPredictedCameraData {
    fn default() -> Self {
        let id = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        Self {
            base: BaseStructure::new(REFLEX_PREDICTED_CAMERA_DATA, 1),
            predicted_world_to_view: id,
            predicted_view_to_clip: id,
            prediction_horizon_us: 0,
        }
    }
}

// Per-feature function pointers (`slGetFeatureFunction` for `FEATURE_LATEWARP` / `FEATURE_REFLEX`).
pub type SlLatewarpSetOptions =
    unsafe extern "C" fn(*const ViewportHandle, *const LatewarpOptions) -> i32;
pub type SlReflexSetCameraData =
    unsafe extern "C" fn(*const ViewportHandle, *const FrameToken, *const ReflexCameraData) -> i32;
pub type SlReflexGetPredictedCameraData = unsafe extern "C" fn(
    *const ViewportHandle,
    *const FrameToken,
    *mut ReflexPredictedCameraData,
) -> i32;

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn latewarp_and_reflex_camera_layouts_match_c_abi() {
        assert_eq!(FEATURE_LATEWARP, 6);
        assert_eq!(offset_of!(LatewarpOptions, latewarp_active), 32);
        assert_eq!(offset_of!(LatewarpOptions, max_warp_angle_deg), 36);
        assert_eq!(size_of::<LatewarpOptions>(), 48);

        assert_eq!(offset_of!(ReflexCameraData, world_to_view), 32);
        assert_eq!(offset_of!(ReflexCameraData, view_to_clip), 96);
        assert_eq!(size_of::<ReflexCameraData>(), 32 + 4 * 64);

        assert_eq!(
            offset_of!(ReflexPredictedCameraData, predicted_world_to_view),
            32
        );
        assert_eq!(
            offset_of!(ReflexPredictedCameraData, prediction_horizon_us),
            160
        );
        assert_eq!(size_of::<ReflexPredictedCameraData>(), 168);
    }
}
