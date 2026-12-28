//! A view read together with the bytes its resources lie in, while neither can be freed.
//!
//! A view names its resources by address. [`super::view`] lets go of the lock of [`VIEWS`] before it answers, so a
//! caller that then read the resource could read one another thread had just freed. The last release of a resource
//! calls [`forget`], which takes that lock alone, *before* the resource's `Box` exists again
//! (`resource::pin`): under the shared lock, a resource named by a live entry is whole.
//!
//! Lock order: [`VIEWS`] is a leaf. [`read_buffers`] takes no lock and releases nothing, and `forget` is called with
//! no other lock held. Do not call anything here with the lock of [`VIEWS`] held (a waiting writer would stop the
//! second read). No lock is added: each of these takes the one shared lock the plain lookup took, and holds it for
//! the one or two resource reads longer.
//!
//! What takes longer than a read (making a texture's image) goes on after the lock with a [`Pin`] taken under it.

use super::batch_memo::Bufs;
use super::*;
use crate::resource::{ResourceDesc, pin::Pin};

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

/// [`view_and_buffers_of_record`] and, for a view of a texture, that texture pinned: it can be read until the [`Pin`]
/// is dropped, whoever releases it meanwhile.
pub(crate) fn pinned_view_of_record(words: [u32; 3]) -> Option<(View, Bufs, Option<Pin>)> {
    let (view, (buffers, pin)) = read_live(words, |v| (read_buffers(v), Pin::texture(v.resources()[0] as This)))?;
    #[cfg(test)]
    if let Some(then) = AFTER_LOOKUP.take() {
        then(view.resources()[0]);
    }
    Some((view, buffers, pin))
}

#[cfg(test)]
thread_local! {
    /// Called once with the resource of the next [`pinned_view_of_record`], the lock let go.
    pub(crate) static AFTER_LOOKUP: std::cell::Cell<Option<fn(usize)>> = const { std::cell::Cell::new(None) };
}

/// [`view`] and, for a view of a texture resource, the texture's memory address and description.
pub(crate) fn view_and_texture(handle: u64) -> Option<(View, Option<(u64, ResourceDesc)>)> {
    read_live(record_at(handle)?, |v| {
        crate::resource::texture_memory(v.resources()[0] as This).map(|(at, desc)| (at as u64, desc))
    })
}

/// [`view`] and the buffers the view names.
pub(crate) fn view_and_buffers(handle: u64) -> Option<(View, Bufs)> {
    record_at(handle).and_then(view_and_buffers_of_record)
}

/// [`view`], its buffers `[resource, counter]`, and any texture resource's `(address, desc)`.
/// Takes no nested lock (copies `ResourceDesc` out before releasing `VIEWS`).
pub(crate) fn view_and_resources(handle: u64) -> Option<(View, Bufs, [Option<(u64, ResourceDesc)>; 2])> {
    let words = record_at(handle)?;
    let (view, (bufs, texs)) = read_live(words, |v| {
        let bufs = read_buffers(v);
        let texs = v.resources().map(|r| {
            crate::resource::texture_memory(r as This).map(|(at, desc)| (at as u64, desc))
        });
        (bufs, texs)
    })?;
    Some((view, bufs, texs))
}

/// The buffers of a view looked up earlier, none if its resources were released since. Hashes the view: for the
/// dumps and traces; a hot path asks [`view_and_buffers`].
pub(crate) fn buffers_of(view: &View) -> Bufs {
    let views = views_read();
    if views.number_of(view).is_some() { read_buffers(view) } else { [None, None] }
}

#[cfg(test)]
#[path = "live_tests.rs"]
mod tests;
