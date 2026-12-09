//! Native PC-port UI context tracking for the `Video Settings` button: shown
//! only on the title's start screen and in its in-game escape menu, as the
//! title's own frames report them (`victory_gpu::screen`: shaders only those
//! screens draw). Legal, first-run, loading, black and live-gameplay frames
//! are [`GameUiContext::Hidden`] and emit zero overlay quads.

use victory_gpu::screen::Screen;
use victory_vulkan::overlay::{ButtonGlyph, PromptHitRect};

use crate::ux_polish::ActiveInputDevice;

/// Which of the title's screens the button belongs to right now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GameUiContext {
    /// Any other frame: no button, no shortcuts.
    #[default]
    Hidden,
    /// The title's start screen.
    TitleScreen,
    /// The in-game escape menu.
    InGamePauseMenu,
}

impl GameUiContext {
    /// The context for the screen the title's last presented frames showed.
    pub fn from_screen(screen: Screen) -> Self {
        match screen {
            Screen::Title => Self::TitleScreen,
            Screen::Pause => Self::InGamePauseMenu,
            Screen::Other => Self::Hidden,
        }
    }

    /// Whether the native `Video Settings` button should be displayed.
    pub fn shows_video_settings_button(self) -> bool {
        !matches!(self, Self::Hidden)
    }

    /// Returns `true` when the player activates the button via mouse click on
    /// its hit rect, `[O]` on keyboard, or `LB + RB` on gamepad.
    pub fn should_open_video_settings(
        self,
        button_rect: Option<PromptHitRect>,
        left_click: Option<(f32, f32)>,
        key_o_pressed: bool,
        pad_lb_rb_pressed: bool,
    ) -> bool {
        if !self.shows_video_settings_button() {
            return false;
        }
        if key_o_pressed || pad_lb_rb_pressed {
            return true;
        }
        match (button_rect, left_click) {
            (Some(rect), Some((px, py))) => rect.contains(px, py),
            _ => false,
        }
    }
}

/// Small shortcut hint shown inside the button.
pub fn video_settings_hint(device: ActiveInputDevice) -> ButtonGlyph {
    match device {
        ActiveInputDevice::Keyboard => ButtonGlyph::Key("O"),
        ActiveInputDevice::Gamepad => ButtonGlyph::Key("LB+RB"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn button_follows_the_titles_screen() {
        assert_eq!(GameUiContext::default(), GameUiContext::Hidden);
        assert!(!GameUiContext::from_screen(Screen::Other).shows_video_settings_button());
        assert_eq!(GameUiContext::from_screen(Screen::Title), GameUiContext::TitleScreen);
        assert_eq!(GameUiContext::from_screen(Screen::Pause), GameUiContext::InGamePauseMenu);
        assert!(GameUiContext::from_screen(Screen::Title).shows_video_settings_button());
        assert!(GameUiContext::from_screen(Screen::Pause).shows_video_settings_button());
    }

    #[test]
    fn activation_respects_context_and_hit_rect() {
        let rect = PromptHitRect { x: 32.0, y: 700.0, w: 300.0, h: 52.0 };
        // Hidden screens: clicks and shortcuts must not open anything.
        assert!(!GameUiContext::Hidden.should_open_video_settings(
            Some(rect),
            Some((100.0, 720.0)),
            true,
            true,
        ));
        for ctx in [GameUiContext::TitleScreen, GameUiContext::InGamePauseMenu] {
            assert!(ctx.should_open_video_settings(Some(rect), Some((100.0, 720.0)), false, false));
            assert!(!ctx.should_open_video_settings(Some(rect), Some((500.0, 500.0)), false, false));
            assert!(ctx.should_open_video_settings(None, None, true, false));
            assert!(ctx.should_open_video_settings(None, None, false, true));
        }
    }

    #[test]
    fn hint_tracks_active_input_device() {
        assert_eq!(video_settings_hint(ActiveInputDevice::Keyboard).label(), "O");
        assert_eq!(video_settings_hint(ActiveInputDevice::Gamepad).label(), "LB+RB");
    }
}
