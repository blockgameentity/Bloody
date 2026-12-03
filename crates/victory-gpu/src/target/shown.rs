//! The frame a title's `Present` shows, as a window wants it.
//!
//! The console's `Present` is a queue method and the images are the title's,
//! so a window has nothing to swap: it takes the shown target's raw handles and
//! blits them. Which target that is follows the same rule a screenshot uses
//! ([`super::write_png_of`]): the resource the present named when a pass drew
//! into it and it has an image, else the last colour target a pass opened on.

use victory_vulkan::presenter::Source;

use super::{LAST_COLOR, PASSED, TARGETS, has};

/// The image to show for a present that named `shown`, or `None` before any
/// pass has drawn.
///
/// Only raw handles leave: the image stays the title's, and the caller uses it
/// within the present call that asked, on the title's own thread.
pub(crate) fn source(shown: Option<usize>) -> Option<Source> {
    let named = shown.filter(|key| {
        PASSED.lock().as_ref().is_some_and(|all| all.contains(key)) && has(*key as super::This)
    });
    let key = named.or_else(|| *LAST_COLOR.lock())?;
    let targets = TARGETS.lock();
    let target = targets.as_ref()?.get(&key)?;
    let image = target.image.handle();
    Some(Source {
        image,
        format: target.image.format(),
        extent: target.image.extent(),
        layout: victory_vulkan::target_layout::get(image),
    })
}
