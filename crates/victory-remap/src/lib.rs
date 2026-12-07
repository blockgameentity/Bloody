//! A controller game played on a keyboard.
//!
//! The title was written for a pad: its input is a controller's buttons, its
//! on-screen prompts are controller glyphs, and its menus say "press A". This
//! crate makes it play on a keyboard without touching the title's files:
//!
//! * [`binding`]: which key is which button, in a file a player edits.
//! * [`pattern`]: IDA-style signatures over the title's memory, so a patch
//!   survives a rebuild of the title but never guesses.
//! * [`patch`]: the write itself, with the rules that make a memory write safe
//!   — locate uniquely, verify the bytes, remember what was there.
//! * [`glyph`]: the button art replaced with the key's, drawn from a bitmap
//!   font so no font file is shipped.
//! * [`scan`]: finding a signature in a file, which is how the signatures in a
//!   run's configuration get written in the first place.
//!
//! Nothing here is `cfg(windows)` and nothing links a platform: the decisions
//! are testable on any host, and a run supplies a [`patch::Target`] over the
//! title's real memory. The Linux side of that lives in `victory-linux`'s
//! `sys` module, and the Windows side stays in `victory-gpu`, which is where
//! the D3D12 layer's own memory work already is. Vulkan is unaffected: this
//! crate never touches the graphics stack, only the bytes an input handler and
//! a texture table live in.
//!
//! ```no_run
//! use victory_remap::{Bindings, Button, Key};
//!
//! let mut bindings = Bindings::default();
//! bindings.bind(Button::A, Key::Space);
//! assert_eq!(bindings.key(Button::A), Key::Space);
//! assert_eq!(bindings.button(Key::Space), Some(Button::A));
//! ```

pub mod binding;
pub mod button;
pub mod glyph;
pub mod key;
pub mod patch;
pub mod pattern;
pub mod scan;

pub use binding::{Bindings, Complaint, Conflict, Look, SwapOffer};
pub use button::Button;
pub use glyph::{GlyphError, Replacement};
pub use key::Key;
pub use patch::{Applied, Patch, Refused, Target};
pub use pattern::{Found, PatternError, Signature, Signatures};
