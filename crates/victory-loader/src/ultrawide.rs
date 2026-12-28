// Ported from VI-Ultrawide (https://github.com/outcome/VI-Ultrawide, commit 9f5c60f,
// `src/patches.rs`), under its licence:
//
// MIT License. Copyright (c) 2026 PicaroDL
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
// associated documentation files (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge, publish, distribute,
// sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or
// substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
// NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
// DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
// OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

//! Ultrawide output for the title (game_scarlett_master.exe 1.0.2.1, Series X profile):
//! `VICTORY_OUTPUT=3440x1440`, off by default (`docs/ultrawide.md`).
//!
//! What is done, a file each: the output and scene size and the pools for it (`resolution`), the
//! cameras' aspect ratio (`camera`), the UI's composite, canvases, loading art and pause submenus
//! (`ui`), the HUD (`hud`), the pause map (`map`), cinematic bars and movies (`cinema`). `sites` lists every place written to, by length
//! and hash. Our code and data are one block near the image (`near`).
//!
//! It is all or nothing: every site is checked before anything is made, and a write that fails takes
//! the ones before it back.

mod asm;
mod camera;
mod cinema;
mod hud;
mod map;
pub mod native_4k;
#[cfg(any(windows, target_os = "linux"))]
mod near;
mod plan;
mod resolution;
pub mod sites;
mod size;
mod ui;

pub use native_4k::{NATIVE_4K_HEAP, NATIVE_4K_PAGES};
#[cfg(any(windows, target_os = "linux"))]
pub use native_4k::apply_native_4k;
pub use size::{Output, asked};

/// What was done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Applied {
    /// Places of the title written to.
    pub sites: usize,
    /// Address of our block.
    pub block: usize,
}

/// Patches the image of `size` bytes at `base` for `output`, or says why nothing was changed.
///
/// # Safety
/// The image is mapped at `base` for `size` bytes, stays mapped, and no thread runs its code yet.
#[cfg(any(windows, target_os = "linux"))]
pub unsafe fn apply(base: usize, size: usize, output: Output) -> Result<Applied, String> {
    // SAFETY: the caller's.
    unsafe { install(base, size, output, &sites::all()) }
}

/// [`apply`], with the hashes of `checked`: every site of the plan must be among them.
///
/// # Safety
/// As [`apply`].
#[cfg(any(windows, target_os = "linux"))]
unsafe fn install(
    base: usize,
    size: usize,
    output: Output,
    checked: &[sites::Site],
) -> Result<Applied, String> {
    use crate::code::{matches, write};

    let differ: Vec<String> = checked
        .iter()
        // SAFETY: the caller's image.
        .filter(|s| unsafe { matches(base, size, s.at, s.len, s.hash) }.is_err())
        .map(|s| format!("+{:#x}", s.at))
        .collect();
    if !differ.is_empty() {
        return Err(format!(
            "{} of {} places are not the bytes expected (another build?), nothing changed: {}",
            differ.len(),
            checked.len(),
            differ.join(", ")
        ));
    }

    let pages = output.target_pages().map_or(0, |n| n as usize * 8);
    let near = near::Near::reserve(base, size, plan::FIXED + pages)
        .ok_or("no free memory within reach of the title's image, nothing changed")?;
    let stock = |site: sites::Site| {
        assert!(
            checked.iter().any(|c| (c.at, c.len) == (site.at, site.len)),
            "an unchecked site"
        );
        // SAFETY: inside the image: `matches` said so of the same place.
        unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.len) }.to_vec()
    };
    let plan = plan::build(output, near.base() - base, &stock);
    let applied = Applied {
        sites: plan.edits.len(),
        block: near.base(),
    };
    if let Err(why) = near.fill(plan.asm.code(), plan.data()) {
        near.release();
        return Err(format!("{why}, nothing changed"));
    }

    let mut written: Vec<(usize, Vec<u8>)> = Vec::new();
    for edit in &plan.edits {
        let at = base + edit.at;
        // SAFETY: a checked site, and nothing runs it yet.
        let old = unsafe { std::slice::from_raw_parts(at as *const u8, edit.bytes.len()) }.to_vec();
        // SAFETY: as above.
        if let Err(why) = unsafe { write(at, &edit.bytes) } {
            // SAFETY: as above.
            let now = unsafe { std::slice::from_raw_parts(at as *const u8, old.len()) };
            if now != old.as_slice() {
                // Written, but the page could not be given its protection back.
                written.push((at, old));
            }
            let mut back = true;
            for (at, old) in &written {
                // SAFETY: written a moment ago.
                back &= unsafe { write(*at, old) }.is_ok();
            }
            return Err(if back {
                near.release();
                format!("+{:#x}: {why}, nothing changed", edit.at)
            } else {
                format!(
                    "+{:#x}: {why}, and the image is left half patched: do not run it",
                    edit.at
                )
            });
        }
        written.push((at, old));
    }
    Ok(applied)
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests;
