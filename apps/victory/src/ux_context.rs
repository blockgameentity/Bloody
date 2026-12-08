//! Native PC-port UI context tracking for the `PC Settings` entry point:
//! shows a subtle, native bottom prompt bar on the Title Screen and inside the
//! in-game Esc / Menu Pause Menu, while emitting zero overlay quads during live
//! gameplay (`GameUiContext::InGame`, Rule 2).

use victory_vulkan::overlay::{ButtonGlyph, PromptHitRect};

use crate::ux_polish::ActiveInputDevice;

/// Current high-level UI context of the title.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GameUiContext {
    /// Front-end / legal / title screens before 3D world frames begin.
    #[default]
    TitleScreen,
    /// Active 3D gameplay with the pause menu closed (Rule 2: zero overlay quads).
    InGame,
    /// In-game pause menu opened via `Esc` (keyboard) or `Menu` (controller).
    InGamePauseMenu,
}

impl GameUiContext {
    /// Transitions from [`Self::TitleScreen`] into [`Self::InGame`] once 3D
    /// world frames start rendering.
    pub fn update_world_state(&mut self, in_3d_world: bool) {
        if in_3d_world && *self == Self::TitleScreen {
            *self = Self::InGame;
        }
    }

    /// Toggles [`Self::InGame`] <-> [`Self::InGamePauseMenu`] when the player
    /// presses `Esc` or `Menu` while the PC Settings overlay is closed.
    pub fn toggle_pause(&mut self) {
        match *self {
            Self::InGame => *self = Self::InGamePauseMenu,
            Self::InGamePauseMenu => *self = Self::InGame,
            Self::TitleScreen => {}
        }
    }

    /// Whether the native bottom `PC Settings` prompt should be displayed.
    pub fn shows_pc_settings_prompt(self) -> bool {
        matches!(self, Self::TitleScreen | Self::InGamePauseMenu)
    }

    /// Returns `true` when the player activates the native `PC Settings` entry
    /// via mouse click on its hit rect, `[O]` on keyboard, or `LB + RB` on gamepad.
    pub fn should_open_pc_settings(
        self,
        prompt_rect: Option<PromptHitRect>,
        left_click: Option<(f32, f32)>,
        key_o_pressed: bool,
        pad_lb_rb_pressed: bool,
    ) -> bool {
        if !self.shows_pc_settings_prompt() {
            return false;
        }
        if key_o_pressed || pad_lb_rb_pressed {
            return true;
        }
        match (prompt_rect, left_click) {
            (Some(rect), Some((px, py))) => rect.contains(px, py),
            _ => false,
        }
    }
}

/// Dynamic button glyph shown next to `PC Settings` in the bottom prompt bar.
pub fn pc_settings_prompt_glyph(device: ActiveInputDevice) -> ButtonGlyph {
    match device {
        ActiveInputDevice::Keyboard => ButtonGlyph::Key("O"),
        ActiveInputDevice::Gamepad => ButtonGlyph::Key("LB+RB"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_transitions_and_prompt_visibility() {
        let mut ctx = GameUiContext::default();
        assert_eq!(ctx, GameUiContext::TitleScreen);
        assert!(ctx.shows_pc_settings_prompt());

        // Esc on TitleScreen does not leave TitleScreen.
        ctx.toggle_pause();
        assert_eq!(ctx, GameUiContext::TitleScreen);

        // Entering 3D world hides the prompt (Rule 2: zero quads in gameplay).
        ctx.update_world_state(true);
        assert_eq!(ctx, GameUiContext::InGame);
        assert!(!ctx.shows_pc_settings_prompt());

        // Pressing Esc / Menu in-game opens the pause menu and reveals PC Settings.
        ctx.toggle_pause();
        assert_eq!(ctx, GameUiContext::InGamePauseMenu);
        assert!(ctx.shows_pc_settings_prompt());

        // Pressing Esc / Menu again returns to clean gameplay.
        ctx.toggle_pause();
        assert_eq!(ctx, GameUiContext::InGame);
        assert!(!ctx.shows_pc_settings_prompt());
    }

    #[test]
    fn prompt_activation_respects_context_and_hit_rect() {
        let rect = PromptHitRect {
            x: 32.0,
            y: 1010.0,
            w: 190.0,
            h: 44.0,
        };
        // In gameplay, clicks and shortcuts must not open PC Settings.
        assert!(!GameUiContext::InGame.should_open_pc_settings(
            Some(rect),
            Some((100.0, 1025.0)),
            true,
            true,
        ));
        // On TitleScreen & InGamePauseMenu, click inside rect opens it; outside does not.
        for ctx in [GameUiContext::TitleScreen, GameUiContext::InGamePauseMenu] {
            assert!(ctx.should_open_pc_settings(Some(rect), Some((100.0, 1025.0)), false, false));
            assert!(!ctx.should_open_pc_settings(Some(rect), Some((500.0, 500.0)), false, false));
            assert!(ctx.should_open_pc_settings(None, None, true, false));
            assert!(ctx.should_open_pc_settings(None, None, false, true));
        }
    }

    #[test]
    fn prompt_glyph_tracks_active_input_device_without_f1() {
        let kb = pc_settings_prompt_glyph(ActiveInputDevice::Keyboard);
        let pad = pc_settings_prompt_glyph(ActiveInputDevice::Gamepad);
        assert_eq!(kb.label(), "O");
        assert_eq!(pad.label(), "LB+RB");
        assert!(!kb.label().contains("F1"));
        assert!(!pad.label().contains("F1"));
    }
}
