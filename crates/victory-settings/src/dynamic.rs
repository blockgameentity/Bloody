//! Rows whose choices are only known at run time (the output device list) and
//! the category a row belongs to.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use parking_lot::RwLock;

use crate::registry::SettingMeta;

static EXTRA: LazyLock<RwLock<BTreeMap<&'static str, Vec<String>>>> =
    LazyLock::new(|| RwLock::new(BTreeMap::new()));

/// Replaces the run-time choices of `key`, offered after the row's static ones
/// (the value is the choice's own text, e.g. a device name).
pub fn set_dynamic_choices(key: &'static str, values: Vec<String>) {
    EXTRA.write().insert(key, values);
}

/// Every selectable `(value, label)` of `meta`: static choices, then run-time ones.
pub fn candidates(meta: &SettingMeta) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = meta
        .values
        .iter()
        .map(|c| (c.value.to_owned(), c.label.to_owned()))
        .collect();
    if let Some(extra) = EXTRA.read().get(meta.key) {
        for v in extra {
            if !out.iter().any(|(val, _)| val == v) {
                out.push((v.clone(), v.clone()));
            }
        }
    }
    out
}

/// Rows that accept any stored value, not only a listed choice (a device that
/// is unplugged right now must still be remembered).
pub(crate) fn is_open(key: &str) -> bool {
    key == "VICTORY_AUDIO_DEVICE"
}

/// Menu category of a setting key: `"audio"` for the sound rows, `"general"` otherwise.
pub fn category(key: &str) -> &'static str {
    if key.starts_with("VICTORY_AUDIO_") {
        "audio"
    } else {
        "general"
    }
}
