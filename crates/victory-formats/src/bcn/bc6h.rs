//! BC6H: HDR endpoints in half-float encodings and 16 three-bit selectors.
//!
//! **Not decoded.** Every BC6H mode reads its endpoints through a different
//! bit layout (10-bit endpoints with a P-bit for some modes, 11 bits plus a
//! P-bit for others, delta-and-two-subset modes on top), and then each
//! endpoint goes through the specification's `unquantize` table before it is a
//! half float. Getting that table wrong returns a plausible HDR picture — an
//! exponent one too large, a negative that came back positive — with nothing
//! downstream able to notice, so this crate refuses rather than approximates.
//!
//! The text here is the one that makes the gap visible: a caller sees which
//! format and why, and a silent block of zeros never reaches a texture.
//! `VICTORY_DUMP_READS` prints it as an error. The CPU detile path never
//! decodes BC6H, so a title's BC6H textures are only affected if someone asks
//! for the decoded texels by hand.
//!
//! # Why it is still a refusal after three attempts
//!
//! Each attempt wrote the mode table and the arithmetic from the specification
//! and none reached a first test: the last one's mode-code read could not reach
//! mode 1 or any of the two-subset codes above 9, and it unquantized the delta
//! endpoints at the delta's width instead of endpoint 0's. Both are the kind of
//! error this module's first paragraph is about — an HDR picture with the wrong
//! exponent — so the work is thrown away rather than committed untested. What
//! a next attempt needs first is the fixture set, not the decoder: one block per
//! endpoint format whose texels are worked out by hand from the specification's
//! `unquantize` and `finish_unquantize` steps.

use super::{BcFormat, Texels};

/// The mode table whose absence is the refusal.
pub(super) const MODES: &str = "BC6H's endpoint modes (0-13, unquantize table)";

/// BC6H is refused, explicitly and by name.
pub(super) fn block(fmt: BcFormat, _block: &[u8], _out: &mut Texels) -> Result<(), String> {
    Err(format!(
        "{}: {} is not decoded on the CPU yet; refusing rather than guessing \
         the endpoint mode",
        fmt.name(),
        MODES
    ))
}
