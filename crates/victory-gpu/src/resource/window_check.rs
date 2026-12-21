//! Is a published shadow window still what the import table answers for its range?
//!
//! `register_import` (a host import made over the range: `import_at`'s 64 MiB chunk, a span grow, `stamp_fill`)
//! overlays whatever it overlaps, shadow windows included, and a rewritten window answers the host copy from then
//! on: the next stamp of a view over the shadow writes a host address, the shadow's own table (`serves`) still says
//! "served" and nothing logs it (w224: both of `fa264909`'s 5.99 MB buffers stayed shadows, the dispatch stayed at
//! 4.1 ms/bind). [`window_state`] reads the table, [`super::devmem_republish`] puts the window back.

use super::overlay::Map;

/// The table's answer for a shadow's range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Window {
    /// Every byte maps to the shadow buffer at the shadow's own offset.
    Whole,
    /// First byte `at` that does not, and the entry that answers it (`start, end, buffer, device`), if any.
    Displaced { at: u64, by: Option<(u64, u64, u64, u64)> },
}

/// `va..va+len` against `all`: every byte must sit in `buffer` and map to `first + (a - va)`.
pub(crate) fn state_in(all: &Map, va: u64, len: u64, buffer: u64, first: u64) -> Window {
    let end = va + len;
    let mut at = va;
    for (r, &(buf, dev, _)) in all.overlapping(&(va..end)) {
        if r.start > at {
            return Window::Displaced { at, by: None };
        }
        let from = r.start.max(at);
        let want = first + (from - va);
        let have = dev + (from - r.start);
        if buf != buffer || have != want {
            return Window::Displaced { at: from, by: Some((r.start, r.end, buf, dev)) };
        }
        at = r.end.min(end);
        if at >= end {
            break;
        }
    }
    if at < end { Window::Displaced { at, by: None } } else { Window::Whole }
}

/// [`state_in`] over the import table; `None` when the table is busy (the caller tries again on its next tick).
pub(crate) fn window_state(va: u64, len: u64, buffer: u64, first: u64) -> Option<Window> {
    let all = super::IMPORTS.try_read()?;
    Some(state_in(&all, va, len, buffer, first))
}
