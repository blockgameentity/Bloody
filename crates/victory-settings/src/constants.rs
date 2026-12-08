//! Centralized pinned component constants (SDK versions, URLs, verified
//! SHA-256 digests, and exact byte sizes for Linux and Windows).
//!
//! Never put zero-placeholder digests or byte sizes here; every entry must
//! carry the verified release artifact digest and exact byte size.

/// Pinned in-source component specification (never read from a remote manifest).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComponentManifest {
    pub name: &'static str,
    pub version: &'static str,
    pub file_name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size_bytes: u64,
    pub licence_url: &'static str,
    pub min_driver_version: &'static str,
}

/// Pinned NVIDIA DLSS SDK tag/version.
pub const DLSS_SDK_VERSION: &str = "310.9.16";
/// Pinned NVIDIA DLSS licence URL.
pub const DLSS_LICENCE_URL: &str = "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt";
/// Minimum NVIDIA driver version for DLSS v310.9.16.
pub const DLSS_MIN_DRIVER_VERSION: &str = "570.00";

/// Pinned NVIDIA DLSS Super Resolution (`libnvidia-ngx-dlss.so`) Linux release.
pub static DLSS_SDK_LINUX: ComponentManifest = ComponentManifest {
    name: "dlss",
    version: DLSS_SDK_VERSION,
    file_name: "libnvidia-ngx-dlss.so.310.9.16",
    url: "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Linux_x86_64/rel/libnvidia-ngx-dlss.so.310.9.16",
    sha256: "30982c937afed85c96b8d313323de9a650a2eec6de1bb0f714b21750f4ce98f6",
    size_bytes: 59_481_944,
    licence_url: DLSS_LICENCE_URL,
    min_driver_version: DLSS_MIN_DRIVER_VERSION,
};

/// Pinned NVIDIA DLSS Ray Reconstruction (`libnvidia-ngx-dlssd.so`) Linux release.
pub static DLSS_RR_SDK_LINUX: ComponentManifest = ComponentManifest {
    name: "dlss-rr",
    version: DLSS_SDK_VERSION,
    file_name: "libnvidia-ngx-dlssd.so.310.9.16",
    url: "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Linux_x86_64/rel/libnvidia-ngx-dlssd.so.310.9.16",
    sha256: "a5d59de18841f15779039dda567a15dd723ba737915f489271fdb5f109fbfb96",
    size_bytes: 48_238_232,
    licence_url: DLSS_LICENCE_URL,
    min_driver_version: DLSS_MIN_DRIVER_VERSION,
};

/// Pinned NVIDIA DLSS Frame Generation / MFG (`libnvidia-ngx-dlssg.so`) Linux release.
pub static DLSS_FG_SDK_LINUX: ComponentManifest = ComponentManifest {
    name: "dlss-fg",
    version: DLSS_SDK_VERSION,
    file_name: "libnvidia-ngx-dlssg.so.310.9.16",
    url: "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Linux_x86_64/rel/libnvidia-ngx-dlssg.so.310.9.16",
    sha256: "574839cae01c835de4d5845c36ca9cf75361f8160bd52397142c36a24e29e6f7",
    size_bytes: 7_391_232,
    licence_url: DLSS_LICENCE_URL,
    min_driver_version: DLSS_MIN_DRIVER_VERSION,
};

/// Pinned NVIDIA DLSS Super Resolution (`nvngx_dlss.dll`) Windows release.
pub static DLSS_SDK_WINDOWS: ComponentManifest = ComponentManifest {
    name: "dlss",
    version: DLSS_SDK_VERSION,
    file_name: "nvngx_dlss.dll",
    url: "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlss.dll",
    sha256: "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e",
    size_bytes: 58_956_912,
    licence_url: DLSS_LICENCE_URL,
    min_driver_version: DLSS_MIN_DRIVER_VERSION,
};

/// Pinned NVIDIA DLSS Ray Reconstruction (`nvngx_dlssd.dll`) Windows release.
pub static DLSS_RR_SDK_WINDOWS: ComponentManifest = ComponentManifest {
    name: "dlss-rr",
    version: DLSS_SDK_VERSION,
    file_name: "nvngx_dlssd.dll",
    url: "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlssd.dll",
    sha256: "b49435ae346f227feafe7bbe937d88277ea0ee7323975ec06488f377fdb46cee",
    size_bytes: 48_343_664,
    licence_url: DLSS_LICENCE_URL,
    min_driver_version: DLSS_MIN_DRIVER_VERSION,
};

/// Pinned NVIDIA DLSS Frame Generation / MFG (`nvngx_dlssg.dll`) Windows release.
pub static DLSS_FG_SDK_WINDOWS: ComponentManifest = ComponentManifest {
    name: "dlss-fg",
    version: DLSS_SDK_VERSION,
    file_name: "nvngx_dlssg.dll",
    url: "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlssg.dll",
    sha256: "8d59d49b36410dd6b62fef2503a5871d347415bd85d943fa0848563a95dd50c7",
    size_bytes: 7_506_544,
    licence_url: DLSS_LICENCE_URL,
    min_driver_version: DLSS_MIN_DRIVER_VERSION,
};

#[cfg(not(windows))]
pub use DLSS_FG_SDK_LINUX as DLSS_FG_SDK;
#[cfg(windows)]
pub use DLSS_FG_SDK_WINDOWS as DLSS_FG_SDK;
#[cfg(not(windows))]
pub use DLSS_RR_SDK_LINUX as DLSS_RR_SDK;
#[cfg(windows)]
pub use DLSS_RR_SDK_WINDOWS as DLSS_RR_SDK;
#[cfg(not(windows))]
pub use DLSS_SDK_LINUX as DLSS_SDK;
#[cfg(windows)]
pub use DLSS_SDK_WINDOWS as DLSS_SDK;

/// All 6 pinned NVIDIA DLSS v310.9.16 component manifests (Linux + Windows).
pub static ALL_DLSS_MANIFESTS: &[&ComponentManifest] = &[
    &DLSS_SDK_LINUX,
    &DLSS_RR_SDK_LINUX,
    &DLSS_FG_SDK_LINUX,
    &DLSS_SDK_WINDOWS,
    &DLSS_RR_SDK_WINDOWS,
    &DLSS_FG_SDK_WINDOWS,
];
