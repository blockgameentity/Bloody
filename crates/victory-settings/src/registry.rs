//! Declarative settings registry and immutable per-frame snapshot types.

use std::collections::BTreeMap;

/// When a setting change takes effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Apply {
    /// Applied immediately without restarting the title.
    Live,
    /// Requires restarting the title (`pending` crash-revert guarded).
    Restart,
}

/// One selectable value for a setting row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Choice {
    pub value: &'static str,
    pub label: &'static str,
}

/// Metadata for a single setting row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SettingMeta {
    pub key: &'static str,
    pub label: &'static str,
    pub help: &'static str,
    pub values: &'static [Choice],
    pub default: &'static str,
    pub apply: Apply,
}

/// Host capabilities used to attach honest `disabled_reason` explanations
/// to optional features (DLSS, Frame Generation, HDR) without hiding them.
#[derive(Debug, Clone, PartialEq, Eq)]
#[derive(Default)]
pub struct Capabilities {
    pub dlss_reason: Option<String>,
    pub frame_gen_reason: Option<String>,
    pub ray_reconstruction_reason: Option<String>,
    pub reflex_reason: Option<String>,
    pub frame_warp_reason: Option<String>,
    pub hdr_reason: Option<String>,
}


impl Capabilities {
    pub(crate) fn disabled_reason(&self, key: &str) -> Option<&str> {
        match key {
            "VICTORY_DLSS" => self.dlss_reason.as_deref(),
            "VICTORY_FRAMEGEN" => self.frame_gen_reason.as_deref(),
            "VICTORY_RAY_RECONSTRUCTION" => self.ray_reconstruction_reason.as_deref(),
            "VICTORY_REFLEX" => self.reflex_reason.as_deref(),
            "VICTORY_FRAME_WARP" => self.frame_warp_reason.as_deref(),
            "VICTORY_HDR" => self.hdr_reason.as_deref(),
            _ => None,
        }
    }
}

/// Resolved state of one setting (`env > file > default`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedSetting {
    pub meta: &'static SettingMeta,
    pub value: String,
    pub file_value: Option<String>,
    pub env_override: Option<String>,
    pub disabled_reason: Option<String>,
}

impl ResolvedSetting {
    /// Display label for the effective value (or raw string if unknown).
    pub fn value_label(&self) -> &str {
        self.meta
            .values
            .iter()
            .find(|c| c.value == self.value)
            .map_or(self.value.as_str(), |c| c.label)
    }

    /// True if an environment variable locks this row from interactive edits.
    pub fn is_locked_by_env(&self) -> bool {
        self.env_override.is_some()
    }

    /// True if either locked by env or disabled due to host capability.
    pub fn is_read_only(&self) -> bool {
        self.env_override.is_some() || self.disabled_reason.is_some()
    }
}

/// Immutable resolved snapshot published through `ArcSwap<Settings>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    pub rows: Vec<ResolvedSetting>,
    pub pending_key: Option<String>,
    pub startup_toast: Option<String>,
}

impl Settings {
    /// Looks up the resolved setting row for `key` (`VICTORY_*`).
    pub fn get(&self, key: &str) -> Option<&ResolvedSetting> {
        self.rows.iter().find(|r| r.meta.key == key)
    }

    /// Returns the effective string value for `key`.
    pub fn value(&self, key: &str) -> Option<&str> {
        self.get(key).map(|r| r.value.as_str())
    }

    /// Returns `true` when `key`'s effective value equals `"1"` or `"on"`.
    pub fn is_on(&self, key: &str) -> bool {
        matches!(self.value(key), Some("1" | "on" | "all"))
    }
}

/// Master registry of user-facing settings.
pub static REGISTRY: &[SettingMeta] = &[
    SettingMeta {
        key: "VICTORY_VSYNC",
        label: "V-Sync",
        help: "Uncapped presents immediately; FIFO locks to display refresh.",
        values: &[
            Choice { value: "off", label: "Uncapped (Off)" },
            Choice { value: "on", label: "V-Sync (FIFO)" },
        ],
        default: "off",
        apply: Apply::Live,
    },
    SettingMeta {
        key: "VICTORY_WINDOW_MODE",
        label: "Window Mode",
        help: "Switch between resizable window and borderless fullscreen.",
        values: &[
            Choice { value: "windowed", label: "Windowed" },
            Choice { value: "borderless", label: "Borderless" },
        ],
        default: "windowed",
        apply: Apply::Live,
    },
    SettingMeta {
        key: "VICTORY_OUTPUT_SIZE",
        label: "Output Resolution",
        help: "Native 1:1 scene and output resolution preset on next start (Native = 4K 3840x2160 1:1).",
        values: &[
            Choice { value: "native", label: "Native 4K (3840x2160)" },
            Choice { value: "1080p", label: "1920x1080 (Native 1:1)" },
            Choice { value: "1440p", label: "2560x1440 (Native 1:1)" },
            Choice { value: "4k", label: "3840x2160 (Native 1:1)" },
            Choice { value: "stock", label: "1440p -> 4K (Console)" },
        ],
        default: "native",
        apply: Apply::Restart,
    },
    // Read from the environment only (`victory_core::output`); it takes any WxH.
    SettingMeta {
        key: "VICTORY_OUTPUT",
        label: "Native Output",
        help: "Native 21:9 rendering. Only the VICTORY_OUTPUT=WxH environment variable is read.",
        values: &[
            Choice { value: "off", label: "Off" },
            Choice { value: "3440x1440", label: "3440x1440" },
        ],
        default: "off",
        apply: Apply::Restart,
    },
    SettingMeta {
        key: "VICTORY_RAYTRACING",
        label: "Ray Tracing",
        help: "Enable hardware-accelerated ray-traced global illumination, reflections, and shadows.",
        values: &[
            Choice { value: "off", label: "Off" },
            Choice { value: "on", label: "On" },
        ],
        default: "on",
        apply: Apply::Restart,
    },
    SettingMeta {
        key: "VICTORY_LOD_QUALITY",
        label: "LOD Quality",
        help: "Geometric meshlet detail and level-of-detail draw distances.",
        values: &[
            Choice { value: "low", label: "Low" },
            Choice { value: "medium", label: "Medium" },
            Choice { value: "high", label: "High" },
            Choice { value: "ultra", label: "Ultra" },
        ],
        default: "high",
        apply: Apply::Restart,
    },
    SettingMeta {
        key: "VICTORY_SHADOW_QUALITY",
        label: "Shadow Quality",
        help: "Directional shadow cascade resolution and local shadow detail.",
        values: &[
            Choice { value: "low", label: "Low" },
            Choice { value: "medium", label: "Medium" },
            Choice { value: "high", label: "High" },
            Choice { value: "ultra", label: "Ultra" },
        ],
        default: "high",
        apply: Apply::Restart,
    },
    SettingMeta {
        key: "VICTORY_REFLECTIONS",
        label: "Reflections",
        help: "Surface and water reflection fidelity (screen-space or ray traced).",
        values: &[
            Choice { value: "low", label: "Low" },
            Choice { value: "high", label: "High" },
            Choice { value: "rt", label: "RT" },
        ],
        default: "rt",
        apply: Apply::Restart,
    },
    SettingMeta {
        key: "VICTORY_VOLUMETRICS",
        label: "Volumetrics",
        help: "Volumetric fog, clouds, and atmospheric scattering resolution.",
        values: &[
            Choice { value: "low", label: "Low" },
            Choice { value: "medium", label: "Medium" },
            Choice { value: "high", label: "High" },
        ],
        default: "high",
        apply: Apply::Restart,
    },
    SettingMeta {
        key: "VICTORY_VIGNETTE",
        label: "Vignette",
        help: "Toggle post-process screen-edge darkening vignette.",
        values: &[
            Choice { value: "on", label: "On" },
            Choice { value: "off", label: "Off" },
        ],
        default: "on",
        apply: Apply::Live,
    },
    SettingMeta {
        key: "VICTORY_SKIP_MOVIE",
        label: "Intro Movies",
        help: "Skip startup Bink2 movies to reach gameplay faster.",
        values: &[
            Choice { value: "all", label: "Skip All" },
            Choice { value: "boot", label: "Skip Boot Logo" },
            Choice { value: "1", label: "Play Once" },
            Choice { value: "off", label: "Keep All" },
        ],
        default: "all",
        apply: Apply::Restart,
    },
    SettingMeta {
        key: "VICTORY_AUDIO_ENDPOINT",
        label: "Audio Output",
        help: "Enable or mute the host XAudio2/WASAPI audio endpoint.",
        values: &[
            Choice { value: "on", label: "Enabled" },
            Choice { value: "0", label: "Muted" },
        ],
        default: "on",
        apply: Apply::Restart,
    },
    SettingMeta {
        key: "VICTORY_AUDIO_VOLUME",
        label: "Master Volume",
        help: "Overall game loudness, 0-100 %.",
        values: &[
            Choice { value: "0", label: "0 %" },
            Choice { value: "10", label: "10 %" },
            Choice { value: "20", label: "20 %" },
            Choice { value: "30", label: "30 %" },
            Choice { value: "40", label: "40 %" },
            Choice { value: "50", label: "50 %" },
            Choice { value: "60", label: "60 %" },
            Choice { value: "70", label: "70 %" },
            Choice { value: "80", label: "80 %" },
            Choice { value: "90", label: "90 %" },
            Choice { value: "100", label: "100 %" },
        ],
        default: "100",
        apply: Apply::Live,
    },
    SettingMeta {
        key: "VICTORY_AUDIO_MUTE",
        label: "Mute",
        help: "Silence all game audio while it keeps running.",
        values: &[
            Choice { value: "off", label: "Off" },
            Choice { value: "on", label: "Muted" },
        ],
        default: "off",
        apply: Apply::Live,
    },
    SettingMeta {
        key: "VICTORY_AUDIO_MUTE_UNFOCUSED",
        label: "Mute When Unfocused",
        help: "Silence the game while its window is not in the foreground.",
        values: &[
            Choice { value: "off", label: "Off" },
            Choice { value: "on", label: "On" },
        ],
        default: "off",
        apply: Apply::Live,
    },
    SettingMeta {
        key: "VICTORY_AUDIO_DEVICE",
        label: "Output Device",
        help: "Sound device for game audio; switching reopens the stream live.",
        values: &[Choice { value: "default", label: "System Default" }],
        default: "default",
        apply: Apply::Live,
    },
    SettingMeta {
        key: "VICTORY_AUDIO_LAYOUT",
        label: "Speaker Layout",
        help: "How the 7.1.4 mix is folded down; never more channels than the device has.",
        values: &[
            Choice { value: "auto", label: "Match Device" },
            Choice { value: "stereo", label: "Stereo" },
            Choice { value: "headphones", label: "Headphones" },
            Choice { value: "5.1", label: "5.1 Surround" },
            Choice { value: "7.1", label: "7.1 Surround" },
        ],
        default: "auto",
        apply: Apply::Live,
    },
    SettingMeta {
        key: "VICTORY_AUDIO_LATENCY",
        label: "Audio Latency",
        help: "Device buffer length: lower reacts faster, higher survives stutter.",
        values: &[
            Choice { value: "5", label: "5 ms" },
            Choice { value: "10", label: "10 ms" },
            Choice { value: "20", label: "20 ms" },
            Choice { value: "40", label: "40 ms" },
            Choice { value: "80", label: "80 ms" },
        ],
        default: "10",
        apply: Apply::Live,
    },
    SettingMeta {
        key: "VICTORY_BOOT_WARM",
        label: "Boot Shader Warm-Up",
        help: "Translate known hot shaders on CPU during loading screens.",
        values: &[
            Choice { value: "1", label: "Enabled" },
            Choice { value: "0", label: "Disabled" },
        ],
        default: "1",
        apply: Apply::Restart,
    },
    SettingMeta {
        key: "VICTORY_DLSS",
        label: "DLSS Super Resolution",
        help: "Use NVIDIA DLSS upscaling on supported RTX GPUs.",
        values: &[
            Choice { value: "0", label: "Off" },
            Choice { value: "1", label: "On" },
        ],
        default: "0",
        apply: Apply::Restart,
    },
    SettingMeta {
        key: "VICTORY_DLSS_QUALITY",
        label: "DLSS Quality",
        help: "Render scale preset for DLSS Super Resolution on next start.",
        values: &[
            Choice { value: "dlaa", label: "DLAA" },
            Choice { value: "quality", label: "Quality" },
            Choice { value: "balanced", label: "Balanced" },
            Choice { value: "performance", label: "Performance" },
            Choice { value: "ultraperformance", label: "Ultra Performance" },
        ],
        default: "quality",
        apply: Apply::Restart,
    },
    SettingMeta {
        key: "VICTORY_DLSS_PRESET",
        label: "DLSS Preset",
        help: "Select the DLSS Super Resolution & Ray Reconstruction neural model.",
        values: &[
            Choice { value: "auto", label: "Auto" },
            Choice { value: "default", label: "Default" },
            Choice { value: "e", label: "E" },
            Choice { value: "f", label: "F" },
            Choice { value: "j", label: "J" },
            Choice { value: "k", label: "K" },
            Choice { value: "l", label: "L" },
            Choice { value: "m", label: "M" },
        ],
        default: "auto",
        apply: Apply::Live,
    },
    SettingMeta {
        key: "VICTORY_FRAMEGEN",
        label: "Frame Generation",
        help: "Native Multi-Frame Generation (2x/3x/4x or Dynamic target FPS) on NVIDIA RTX.",
        values: &[
            Choice { value: "0", label: "Off" },
            Choice { value: "2x", label: "2x" },
            Choice { value: "3x", label: "3x" },
            Choice { value: "4x", label: "4x" },
            Choice { value: "dynamic", label: "Dynamic" },
        ],
        default: "0",
        apply: Apply::Live,
    },
    SettingMeta {
        key: "VICTORY_FRAMEGEN_TARGET",
        label: "Dynamic FG Target",
        help: "Target frame rate used when Frame Generation is set to Dynamic.",
        values: &[
            Choice { value: "120", label: "120 FPS" },
            Choice { value: "144", label: "144 FPS" },
            Choice { value: "165", label: "165 FPS" },
            Choice { value: "240", label: "240 FPS" },
        ],
        default: "144",
        apply: Apply::Live,
    },
    SettingMeta {
        key: "VICTORY_RAY_RECONSTRUCTION",
        label: "Ray Reconstruction",
        help: "Replace traditional ray-tracing denoisers with NVIDIA DLSS Ray Reconstruction.",
        values: &[
            Choice { value: "0", label: "Off" },
            Choice { value: "1", label: "On" },
        ],
        default: "0",
        apply: Apply::Live,
    },
    SettingMeta {
        key: "VICTORY_REFLEX",
        label: "NVIDIA Reflex 2",
        help: "Minimize system latency via VK_NV_low_latency2, optionally with Reflex 2 Frame Warp.",
        values: &[
            Choice { value: "off", label: "Off" },
            Choice { value: "on", label: "On (Low Latency)" },
            Choice { value: "boost", label: "On + Boost" },
            Choice { value: "reflex2", label: "Reflex 2 (Frame Warp)" },
            Choice { value: "reflex2_boost", label: "Reflex 2 + Boost" },
        ],
        default: "off",
        apply: Apply::Live,
    },
    SettingMeta {
        key: "VICTORY_FRAME_WARP",
        label: "Frame Warp",
        help: "Late-input camera reprojection before present (Auto follows Reflex 2; On forces Vulkan compute).",
        values: &[
            Choice { value: "auto", label: "Auto (Follow Reflex 2)" },
            Choice { value: "off", label: "Off" },
            Choice { value: "on", label: "On (Vulkan Compute)" },
        ],
        default: "auto",
        apply: Apply::Live,
    },
    SettingMeta {
        key: "VICTORY_HDR",
        label: "HDR Output",
        help: "Output HDR10 scRGB/PQ when supported by display and swapchain.",
        values: &[
            Choice { value: "off", label: "SDR (Off)" },
            Choice { value: "on", label: "HDR10" },
        ],
        default: "off",
        apply: Apply::Restart,
    },
];

/// Looks up metadata for `key`.
pub fn meta_for(key: &str) -> Option<&'static SettingMeta> {
    REGISTRY.iter().find(|m| m.key == key)
}

pub(crate) fn resolve_all(
    file_values: &BTreeMap<String, String>,
    env: impl Fn(&str) -> Option<String>,
    caps: &Capabilities,
    pending_key: Option<String>,
    startup_toast: Option<String>,
) -> Settings {
    let mut rows: Vec<ResolvedSetting> = REGISTRY
        .iter()
        .map(|meta| {
            let env_override = env(meta.key).filter(|v| !v.trim().is_empty());
            let file_value = file_values
                .get(meta.key)
                .filter(|v| {
                    crate::dynamic::is_open(meta.key) && !v.is_empty()
                        || meta.values.iter().any(|c| c.value == v.as_str())
                })
                .cloned();
            let value = env_override
                .clone()
                .or_else(|| file_value.clone())
                .unwrap_or_else(|| meta.default.to_owned());
            ResolvedSetting {
                meta,
                value,
                file_value,
                env_override,
                disabled_reason: caps.disabled_reason(meta.key).map(str::to_owned),
            }
        })
        .collect();
    let rt_off = rows
        .iter()
        .find(|r| r.meta.key == "VICTORY_RAYTRACING")
        .is_some_and(|r| r.value == "off");
    if rt_off
        && let Some(rr) = rows
            .iter_mut()
            .find(|r| r.meta.key == "VICTORY_RAY_RECONSTRUCTION")
    {
        rr.disabled_reason = Some("needs Ray Tracing On".to_owned());
    }
    Settings {
        rows,
        pending_key,
        startup_toast,
    }
}
