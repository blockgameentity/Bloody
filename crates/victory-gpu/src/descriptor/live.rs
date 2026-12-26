//! A view read together with the bytes its resources lie in, while neither can be freed.
//!
//! A view names its resources by address. [`super::view`] lets go of the lock of [`VIEWS`] before it answers, so a
//! caller that then read the resource could read one another thread had just freed. The last release of a resource
//! calls [`forget`], which takes that lock alone, *before* the resource's `Box` exists again
//! (`resource::before_free`): under the shared lock, a resource named by a live entry is whole.
//!
//! Lock order: [`VIEWS`] is a leaf. [`read_buffers`] takes no lock and releases nothing, and `forget` is called with
//! no other lock held. Do not call anything here with the lock of [`VIEWS`] held (a waiting writer would stop the
//! second read). No lock is added: each of these takes the one shared lock the plain lookup took, and holds it for
//! the one or two resource reads longer.

use super::batch_memo::Bufs;
use super::*;

/// The memory and size of the buffers `view` names, `[resource, counter]`; `None` for a texture or no resource.
/// Only while the resources cannot be freed: under the lock of [`VIEWS`], with the view's entry live.
fn read_buffers(view: &View) -> Bufs {
    view.resources().map(|r| crate::resource::buffer_bytes(r as This).map(|(at, len)| (at as u64, len)))
}

/// The view `words` name, if alive, and what `read` says of it before its resources can be freed.
/// `read` must take no lock and release no object.
fn read_live<R>(words: [u32; 3], read: impl FnOnce(&View) -> R) -> Option<(View, R)> {
    let [tag, i, generation] = words;
    if tag != VIEW_TAG {
        return None;
    }
    if generation >> KIND_SHIFT != 0 {
        // Constant and placed records: no resource object.
        let view = view_at(i, generation)?;
        let said = read(&view);
        return Some((view, said));
    }
    let views = views_read();
    let (view, current) = views.list.get(i as usize)?;
    if *current != generation {
        return None;
    }
    Some((view.clone(), read(view)))
}

/// [`view_of_record`] and the buffers the view names.
pub(crate) fn view_and_buffers_of_record(words: [u32; 3]) -> Option<(View, Bufs)> {
    read_live(words, read_buffers)
}

/// [`view`] and the buffers the view names.
pub(crate) fn view_and_buffers(handle: u64) -> Option<(View, Bufs)> {
    record_at(handle).and_then(view_and_buffers_of_record)
}

/// The buffers of a view looked up earlier, none if its resources were released since. Hashes the view: for the
/// dumps and traces; a hot path asks [`view_and_buffers`].
pub(crate) fn buffers_of(view: &View) -> Bufs {
    let views = views_read();
    if views.index.contains_key(view) { read_buffers(view) } else { [None, None] }
}

#[cfg(test)]
#[path = "live_tests.rs"]
mod tests;
