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

use std::cell::{OnceCell, RefCell};
use std::mem::MaybeUninit;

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

/// Compact 24-byte view of a buffer shape for `stamp_cbv` (avoids copying the 56-byte `ResourceDesc`).
#[derive(Clone, Copy)]
pub(super) struct LeanShape {
    pub unordered: bool,
    pub volatile: bool,
    pub off: u64,
    pub size: u32,
    pub word6: u32,
}

const SLOTS: usize = 1024;
const BIT_WORDS: usize = SLOTS / 64;

use victory_blood::low_stamp::LowShape;

/// SoA shape cache: texture hits touch only `tags` (4 KiB) and `is_buf` (128 B) and never read the 80-byte `Shape`.
/// `lean` mirrors compact 24-byte buffer descriptors for `stamp_cbv::low_blood`.
struct ShapeTable {
    /// Shape number + 1 (`0` = empty).
    tags: [u32; SLOTS],
    /// Bit `idx` is 1 when `tags[idx]` holds a buffer [`Shape`] in `shapes[idx]`.
    is_buf: [u64; BIT_WORDS],
    lean: [LowShape; SLOTS],
    shapes: [MaybeUninit<Shape>; SLOTS],
}

impl ShapeTable {
    fn new() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        // SAFETY: all-zero `tags` and `is_buf` mark every slot empty; `shapes` entries are `MaybeUninit`
        // and only read when `tags[idx] == id + 1` and bit `idx` of `is_buf` is 1.
        unsafe {
            let p = std::alloc::alloc_zeroed(layout).cast::<Self>();
            if p.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(p)
        }
    }

    #[inline(always)]
    fn buf_bit(&self, idx: usize) -> bool {
        (self.is_buf[idx >> 6] >> (idx & 63)) & 1 != 0
    }

    #[inline(always)]
    fn set_buf_bit(&mut self, idx: usize, on: bool) {
        let word = &mut self.is_buf[idx >> 6];
        let mask = 1u64 << (idx & 63);
        if on {
            *word |= mask;
        } else {
            *word &= !mask;
        }
    }
}

thread_local! {
    /// Shape number + 1 (0: empty) and what it came to; direct mapped, heap-boxed (tiny `PT_TLS`).
    static SHAPES: OnceCell<RefCell<Box<ShapeTable>>> = const { OnceCell::new() };
}

/// Forgets this thread's shapes (tests).
#[cfg(test)]
pub(super) fn clear() {
    SHAPES.with(|s| {
        if let Some(cell) = s.get() {
            let mut t = cell.borrow_mut();
            t.tags = [0; SLOTS];
            t.is_buf = [0; BIT_WORDS];
        }
    });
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

/// Compact buffer view shape for `id`, or `None` for a texture view (or unknown id).
/// Texture hits return without copying `ResourceDesc` or touching `shapes`.
#[inline]
pub(super) fn lookup(id: u32) -> Option<LeanShape> {
    let idx = id as usize & (SLOTS - 1);
    let tag = id.wrapping_add(1);
    SHAPES.with(|once| {
        let cell = once.get_or_init(|| RefCell::new(ShapeTable::new()));
        {
            let t = cell.borrow();
            if t.tags[idx] == tag {
                if !t.buf_bit(idx) {
                    return None;
                }
                // SAFETY: `tags[idx] == tag` and `buf_bit(idx)` guarantees `shapes[idx]` is initialized.
                let s = unsafe { t.shapes[idx].assume_init_ref() };
                return Some(LeanShape {
                    unordered: s.unordered,
                    volatile: s.volatile,
                    off: s.off,
                    size: s.size,
                    word6: s.word6,
                });
            }
        }
        let found = compute(id)?;
        let mut t = cell.borrow_mut();
        t.tags[idx] = tag;
        match found {
            Some(s) => {
                t.shapes[idx].write(s);
                t.lean[idx] = LowShape {
                    off: s.off,
                    size: s.size,
                    word6: s.word6,
                    flags: u32::from(s.unordered) | (u32::from(s.volatile) << 1),
                    pad: 0,
                };
                t.set_buf_bit(idx, true);
                Some(LeanShape {
                    unordered: s.unordered,
                    volatile: s.volatile,
                    off: s.off,
                    size: s.size,
                    word6: s.word6,
                })
            }
            None => {
                t.set_buf_bit(idx, false);
                None
            }
        }
    })
}

/// Borrows the thread-local flat shape arrays `(tags, is_buf, lean)` for `low_blood::try_walk`.
/// Returns `None` if no shape has been populated on this thread yet.
#[inline]
pub(super) fn with_low_table<R>(f: impl FnOnce(*const u32, *const u64, *const LowShape) -> R) -> Option<R> {
    SHAPES.with(|once| {
        let cell = once.get()?;
        let t = cell.borrow();
        Some(f(t.tags.as_ptr(), t.is_buf.as_ptr(), t.lean.as_ptr()))
    })
}

/// Calls `f` with the cached `ResourceDesc` of buffer shape `id` without copying it by value.
#[inline]
pub(super) fn with_desc<R>(id: u32, f: impl FnOnce(&ResourceDesc) -> R) -> Option<R> {
    let idx = id as usize & (SLOTS - 1);
    let tag = id.wrapping_add(1);
    SHAPES.with(|once| {
        let cell = once.get()?;
        let t = cell.borrow();
        if t.tags[idx] == tag && t.buf_bit(idx) {
            // SAFETY: `tags[idx] == tag` and `buf_bit(idx)` guarantees `shapes[idx]` is initialized.
            let s = unsafe { t.shapes[idx].assume_init_ref() };
            return Some(f(&s.desc));
        }
        None
    })
}

/// The buffer view shape numbered `id`, or `None` for a texture view (or a number no shape has).
#[cfg(test)]
pub(super) fn shape(id: u32) -> Option<Shape> {
    let idx = id as usize & (SLOTS - 1);
    let tag = id.wrapping_add(1);
    SHAPES.with(|once| {
        let cell = once.get_or_init(|| RefCell::new(ShapeTable::new()));
        {
            let t = cell.borrow();
            if t.tags[idx] == tag {
                return if t.buf_bit(idx) {
                    // SAFETY: `tags[idx] == tag` and `buf_bit(idx)` guarantees initialization.
                    Some(unsafe { t.shapes[idx].assume_init() })
                } else {
                    None
                };
            }
        }
        let found = compute(id)?;
        let mut t = cell.borrow_mut();
        t.tags[idx] = tag;
        match found {
            Some(s) => {
                t.shapes[idx].write(s);
                t.lean[idx] = LowShape {
                    off: s.off,
                    size: s.size,
                    word6: s.word6,
                    flags: u32::from(s.unordered) | (u32::from(s.volatile) << 1),
                    pad: 0,
                };
                t.set_buf_bit(idx, true);
                Some(s)
            }
            None => {
                t.set_buf_bit(idx, false);
                None
            }
        }
    })
}
