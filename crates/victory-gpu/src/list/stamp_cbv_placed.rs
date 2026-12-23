//! Placed buffer views in the lean stamp (`VICTORY_PLACED_FAST`: unset = on, `=0` the old whole stamp, `=memo` the lean
//! stamp only after the stamp memo missed). See `stamp_cbv` for the run the lean stamp maps through.
//!
//! A placed view's record is its address and the number of its *shape* (`descriptor::placed_record`): the resource
//! description words and the view's words but the address. Shapes are only appended to the table of views and never
//! change, so what a buffer view's stamp takes from its shape (the byte window of `buffer_view_window`, the stride
//! word, whether the table cache must keep an eye on it) is computed once per shape and thread, here, and a record
//! costs one array lookup instead of the table's read lock, the decode, the description rebuilt from words and
//! `resolved_shape`/`layout` lookups (the whole stamp's `view_of_record`, `ResourceDesc::from_words`, `placed_volatile`).
//! Shapes of textures are remembered as such (`None`): they stay on the whole stamp.
//!
//! A buffer UAV (`unordered`) is stamped as the whole stamp does it: its range is noted for the tile map first
//! (`vram_tiles_wait::note_view`, `written::note_range`), then it takes the run. A buffer SRV also tells the table
//! cache its texture keys, as the whole stamp does (a buffer's key is never volatile), and the heap owner note.

use std::cell::RefCell;

use crate::resource::ResourceDesc;

use super::stamp_view::buffer_view_window;

/// What a buffer view's stamp takes from its shape.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub unordered: bool,
    /// The window `buffer_view_window` found: first byte, byte size, stride word (word 6 of the slot).
    pub off: u64,
    pub size: u32,
    pub word6: u32,
    /// `placed_volatile::checked`: a buffer description has no texture layout, so `false`; kept as the whole stamp asks it.
    pub volatile: bool,
    pub desc: ResourceDesc,
}

const SLOTS: usize = 1024;

type ShapeTable = [(u32, Option<Shape>); SLOTS];

thread_local! {
    /// Shape number + 1 (0: empty) and what it came to; direct mapped.
    static SHAPES: RefCell<Option<Box<ShapeTable>>> = const { RefCell::new(None) };
}

/// Forgets this thread's shapes (tests).
#[cfg(test)]
pub(super) fn clear() {
    SHAPES.with(|s| *s.borrow_mut() = None);
}

fn compute(id: u32) -> Option<Option<Shape>> {
    let (unordered, res, desc) = crate::descriptor::placed_shape(id)?;
    // A texture: the whole stamp's.
    if res[0] != 1 || desc[1] != 1 {
        return Some(None);
    }
    let rd = ResourceDesc::from_words(res);
    let (off, size, word6) = buffer_view_window(unordered, &desc, u64::from(rd.buffer_byte_size()));
    // The whole stamp asks `checked(addr, desc)` with the view's own address, non-zero here (`addr != 0`).
    let volatile = crate::pipeline::placed_volatile::checked(1, &rd);
    Some(Some(Shape { unordered, off, size, word6, volatile, desc: rd }))
}

/// The buffer view shape numbered `id`, or `None` for a texture view (or a number no shape has).
#[inline]
pub(super) fn shape(id: u32) -> Option<Shape> {
    let idx = id as usize & (SLOTS - 1);
    let tag = id.wrapping_add(1);
    SHAPES.with(|c| {
        if let Some(table) = c.borrow().as_deref() {
            let e = &table[idx];
            if e.0 == tag {
                return e.1;
            }
        }
        let found = compute(id)?;
        let mut c = c.borrow_mut();
        let table = c.get_or_insert_with(|| vec![(0, None); SLOTS].into_boxed_slice().try_into().ok().expect("SLOTS shape table"));
        table[idx] = (tag, found);
        found
    })
}
