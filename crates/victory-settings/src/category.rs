//! Settings screen categories: which left-column tab a registry row lives under.
//!
//! Derived from the row's key so the registry itself stays a flat list (new
//! rows, e.g. audio ones, land in the right tab without touching this table
//! when their key names the area).

use crate::menu::{MenuRowView, RowKind};

/// One tab of the full-screen settings menu, in display order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Category {
    Display,
    Graphics,
    Audio,
    Controls,
    Performance,
    Advanced,
}

impl Category {
    /// Every tab in the order the left column lists them.
    pub const ALL: [Category; 6] = [
        Self::Display,
        Self::Graphics,
        Self::Audio,
        Self::Controls,
        Self::Performance,
        Self::Advanced,
    ];

    /// Upper-case heading as the title writes its own tabs.
    pub fn label(self) -> &'static str {
        match self {
            Self::Display => "DISPLAY",
            Self::Graphics => "GRAPHICS",
            Self::Audio => "AUDIO",
            Self::Controls => "CONTROLS",
            Self::Performance => "PERFORMANCE",
            Self::Advanced => "ADVANCED",
        }
    }

    /// Case-insensitive parse of a name or the first letters of one
    /// (`VICTORY_MENU_OPEN_AT=<s>:<category>`).
    pub fn parse(name: &str) -> Option<Self> {
        let n = name.trim().to_ascii_lowercase();
        if n.is_empty() {
            return None;
        }
        Self::ALL
            .into_iter()
            .find(|c| c.label().to_ascii_lowercase().starts_with(&n))
    }
}

/// Category of a registry key.
pub fn category_of_key(key: &str) -> Category {
    const AUDIO: [&str; 6] = ["AUDIO", "VOLUME", "MUTE", "SPATIAL", "SOUND", "MIXER"];
    if !key.contains("VOLUMETRIC") && AUDIO.iter().any(|a| key.contains(a)) {
        return Category::Audio;
    }
    match key {
        "VICTORY_VSYNC" | "VICTORY_WINDOW_MODE" | "VICTORY_OUTPUT_SIZE" | "VICTORY_OUTPUT"
        | "VICTORY_HDR" => Category::Display,
        "VICTORY_BOOT_WARM" => Category::Performance,
        "VICTORY_SKIP_MOVIE" => Category::Advanced,
        k if k.contains("DLSS")
            || k.contains("FRAMEGEN")
            || k.contains("RAY")
            || k.contains("QUALITY")
            || matches!(
                k,
                "VICTORY_REFLECTIONS"
                    | "VICTORY_VOLUMETRICS"
                    | "VICTORY_VIGNETTE"
                    | "VICTORY_REFLEX"
                    | "VICTORY_FRAME_WARP"
            ) =>
        {
            Category::Graphics
        }
        k if k.contains("SHADER") || k.contains("PIPELINE") || k.contains("WARM") => {
            Category::Performance
        }
        _ => Category::Advanced,
    }
}

/// Category a menu row belongs to. Actions that open the remapper live under
/// Controls; the other actions (restart, folder, reset, close) under Advanced.
pub fn category_of_row(row: &MenuRowView) -> Category {
    match row.kind {
        RowKind::Setting { key, .. } => category_of_key(key),
        RowKind::ActionKeybinds => Category::Controls,
        _ => Category::Advanced,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::REGISTRY;

    #[test]
    fn every_registry_row_has_a_category_and_audio_rows_land_in_audio() {
        for m in REGISTRY {
            let c = category_of_key(m.key);
            if m.key.contains("AUDIO") {
                assert_eq!(c, Category::Audio, "{}", m.key);
            }
        }
        assert_eq!(category_of_key("VICTORY_VOLUMETRICS"), Category::Graphics);
        assert_eq!(category_of_key("VICTORY_VSYNC"), Category::Display);
        assert_eq!(category_of_key("VICTORY_OUTPUT"), Category::Display);
        assert_eq!(category_of_key("VICTORY_DLSS_PRESET"), Category::Graphics);
        assert_eq!(category_of_key("VICTORY_AUDIO_MASTER_VOLUME"), Category::Audio);
        assert_eq!(category_of_key("VICTORY_BOOT_WARM"), Category::Performance);
        assert_eq!(category_of_key("VICTORY_REFLEX"), Category::Graphics);
        assert_eq!(category_of_key("VICTORY_FRAME_WARP"), Category::Graphics);
    }

    #[test]
    fn parse_accepts_prefixes() {
        assert_eq!(Category::parse("audio"), Some(Category::Audio));
        assert_eq!(Category::parse("Con"), Some(Category::Controls));
        assert_eq!(Category::parse("zzz"), None);
    }
}
