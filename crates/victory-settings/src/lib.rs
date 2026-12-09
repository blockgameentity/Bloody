//! Portable settings registry, lock-free snapshot (`ArcSwap`), `victory.toml`
//! persistence (`toml_edit`), crash-revert (`pending`), live file watching, and
//! overlay menu controller (`PLAN_UX.md` Step 3).

mod category;
pub mod constants;
mod download;
mod dynamic;
mod menu;
mod persistence;
mod registry;
mod sha256;
mod store;
mod watch;

pub use dynamic::{candidates, category, set_dynamic_choices};
pub use download::{
    ALL_DLSS_MANIFESTS, ComponentDownloader, ComponentManifest, DLSS_FG_SDK, DLSS_RR_SDK,
    DLSS_SDK, DownloadState, DownloadStatus, RetryPolicy, component_final_path,
    component_part_path,
};
pub use category::{Category, category_of_key, category_of_row};
pub use menu::{MenuAction, MenuController, MenuKey, MenuRowView, RowKind};
pub use persistence::{
    DEFAULT_FILE_NAME, default_settings_path, open_folder, read_settings_file,
};
pub use registry::{Apply, Capabilities, Choice, REGISTRY, ResolvedSetting, SettingMeta, Settings};
pub use sha256::{Sha256, sha256_hex};
pub use store::{START_REVERTED_TOAST, SettingsStore};
pub use watch::FileWatcher;

#[cfg(test)]
mod download_tests;
#[cfg(test)]
mod tests;
