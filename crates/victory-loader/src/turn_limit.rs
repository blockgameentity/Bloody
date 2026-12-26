//! `VICTORY_TURN_LIMIT=0`: the title keeps its motion vectors while the camera turns fast
//! (game_scarlett_master.exe 1.0.2.1).
//!
//! What the title does, in the function at +0x874e80: once a frame it takes the angle between this
//! frame's camera and the last one's, in degrees, and compares it with the frame's time multiplied by a
//! tunable (degrees a second). Past that it jumps (+0x8752d4, a `ja`) to the code that treats the
//! frame as a camera cut: the last frame's matrices are replaced by this one's. The passes that
//! reproject (temporal anti-aliasing, reflections, denoisers) then find no camera motion in that frame
//! and mix pixels of other places, seen as smearing or shimmer in a quick turn with the mouse. A
//! pad turns too slowly to get there. The title's own cut flags are tested before, by other
//! branches, so real cuts stay cuts.
//!
//! With the switch the `ja` is six `nop`s. The default is the title's own code: the longer motion
//! vectors also lengthen motion blur in such turns, and no picture has been compared yet.
//!
//! The site is vodka's (GPL-3.0, `larp-game/src/hooks.rs` `turn_limit`; first in SASKOMANDO's
//! launcher). Checked by hash before anything is written, as in [`crate::boot_patches`].

use crate::boot_patches::Site;

/// The `ja rel32` that makes a fast turn a cut.
pub const SITE: Site = Site {
    name: "turn-limit",
    at: 0x8752d4,
    len: 6,
    hash: "f22f58eb5ee550576f52ad1de7d9fb20",
    code: |_| vec![0x90; 6],
};

/// Whether `VICTORY_TURN_LIMIT` (`spec`) asks for the limit to go.
pub fn lifted(spec: Option<&str>) -> bool {
    matches!(spec.map(str::trim), Some("0" | "off"))
}

/// Takes the limit out of the image of `size` bytes at `base`, whatever the environment says.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(any(windows, target_os = "linux"))]
pub unsafe fn lift(base: usize, size: usize) -> crate::boot_patches::Patched {
    // SAFETY: the caller's.
    unsafe { crate::boot_patches::patch(base, size, &SITE) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_zero_lifts_the_limit() {
        assert!(lifted(Some("0")) && lifted(Some(" off ")));
        assert!(!lifted(None) && !lifted(Some("")) && !lifted(Some("1")));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_site_with_other_bytes_is_left_alone() {
        use crate::boot_patches::Patched;
        let size = 0x876000;
        let mut image = memmap2::MmapMut::map_anon(size).expect("memory");
        image[SITE.at..SITE.at + 6].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
        // SAFETY: our own memory; nothing runs it.
        let done = unsafe { lift(image.as_ptr() as usize, size) };
        assert!(matches!(done, Patched::Differs(_)), "{done:?}");
        assert_eq!(image[SITE.at..SITE.at + 6], [1, 2, 3, 4, 5, 6]);
        // SAFETY: as above; the site is outside a shorter image.
        assert!(matches!(unsafe { lift(image.as_ptr() as usize, SITE.at) }, Patched::Failed(_)));
    }

    /// On the retail file (`VICTORY_DISPLAY_PROFILE_TEST_IMAGE=<game_scarlett_master.exe>`): the bytes
    /// are a `ja` to the reset code, they become `nop`s, and nothing beside them changes.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_retail_branch_becomes_nops() {
        use crate::boot_patches::Patched;
        let Some(path) = std::env::var_os("VICTORY_DISPLAY_PROFILE_TEST_IMAGE") else { return };
        let file = std::fs::read(path).expect("the title");
        let info = victory_pe::ImageInfo::parse(&file).expect("a PE image");
        let rva = SITE.at as u32;
        let at = info.rva_to_file_offset(rva).expect("inside a section") as usize;
        let near = 0x100;
        let size = SITE.at + near;
        let mut image = memmap2::MmapMut::map_anon(size).expect("memory");
        image[SITE.at - near..].copy_from_slice(&file[at - near..at + near]);
        let before = image[SITE.at - near..].to_vec();
        assert_eq!(before[near..near + 2], [0x0f, 0x87], "ja rel32");
        let rel = i32::from_le_bytes(before[near + 2..near + 6].try_into().unwrap());
        assert_eq!(SITE.at as i64 + 6 + i64::from(rel), 0x875600);
        // SAFETY: our own memory; nothing runs it.
        assert_eq!(unsafe { lift(image.as_ptr() as usize, size) }, Patched::Done);
        let mut want = before;
        want[near..near + 6].fill(0x90);
        assert_eq!(image[SITE.at - near..], want);
    }
}
