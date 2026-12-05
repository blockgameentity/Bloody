//! Applies `victory_loader::boot_patches` to a loaded image and says what
//! became of each site.

/// Patches the title's slow boot steps (`VICTORY_BOOT_PATCHES=0` leaves
/// them as they are).
#[cfg(any(windows, target_os = "linux"))]
pub fn apply_boot_patches(base: usize, size: usize) {
    use victory_loader::boot_patches::{Patched, SITES, apply};
    // SAFETY: the image stays mapped and nothing of it has run yet.
    let done = unsafe { apply(base, size, &SITES) };
    for (site, done) in SITES.iter().zip(done) {
        let what = match done {
            Patched::Done => "applied".to_owned(),
            Patched::Off => "off (VICTORY_BOOT_PATCHES)".to_owned(),
            Patched::Differs(found) => {
                format!("left alone: not the bytes expected, they hash to {found} (another build?)")
            }
            Patched::Failed(why) => format!("left alone: {why}"),
        };
        println!("boot patch     +{:#x} {}: {what}", site.at, site.name);
    }
}
