//! The bytes a descriptor record names, remembered by the thread that asks: what the trace of the small ranges reads of every slot.
//!
//! `VICTORY_TRACE_MEMO` (default on, `=0` = every slot looked up). While a counter may move, [`super::stamp_trace`] looks at every slot of
//! every table a dispatch binds. It took the lock of the table of views twice a slot (`view_of_record`, `buffers_of`) and hashed the view,
//! on five recording threads at once: 15 us a dispatch in w332 (`t.ei.flush_bind` 111 s), and most of the 22 s of a plain run (w331), from
//! its first seconds. The answer follows from the record alone:
//!
//! * a constant view names its bytes in the record;
//! * a placed view names a shape, which is never changed or removed, and an address;
//! * a table entry names a view of a resource until it is freed, which `descriptor::entry_frees` counts (the rule of `stamp_memo.rs`).
//!   The count is read before the view, so a free in between only makes the next look go to the table again.
use std::cell::RefCell;
use std::sync::OnceLock;

/// Records a thread keeps (32 bytes each), by a hash of the record.
const KEPT: usize = 2048;

#[derive(Clone, Copy, Default)]
struct Entry {
    index: u32,
    /// 0 = empty: no record has it.
    generation: u32,
    frees: u32,
    host: u64,
    /// 0 = the record names no bytes.
    len: u64,
}

thread_local! {
    static KNOWN: RefCell<Vec<Entry>> = const { RefCell::new(Vec::new()) };
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TRACE_MEMO").map_or(true, |v| v.trim() != "0"))
}

/// The address and length of what the record names, looked up, plus whether a live view existed.
fn look_up_checked(record: [u32; 3]) -> (Option<(u64, u64)>, bool) {
    let view = crate::descriptor::view_of_record(record);
    let existed = view.is_some();
    let found = match crate::frame_dump::host_and_full(view) {
        (Some(host), Some(len)) => Some((host, len)),
        _ => None,
    };
    (found, existed)
}

/// The address and length of what the record names, looked up.
pub(super) fn look_up(record: [u32; 3]) -> Option<(u64, u64)> {
    look_up_checked(record).0
}

/// [`look_up`], from memory where it can be.
#[inline]
pub(super) fn resolve(record: [u32; 3]) -> Option<(u64, u64)> {
    use crate::descriptor::{RecordKind, record_kind};
    let [_, index, generation] = record;
    let kind0 = match record_kind(record)? {
        RecordKind::Constant => return crate::descriptor::constant_view(record).map(|(at, len)| (at, u64::from(len))),
        RecordKind::Placed => false,
        RecordKind::Entry => true,
    };
    if generation == 0 {
        return look_up(record);
    }
    let frees = if kind0 { crate::descriptor::entry_frees(index) } else { 0 };
    let hash = (u64::from(index) | u64::from(generation) << 32).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let at = (hash >> 53) as usize;
    KNOWN.with_borrow_mut(|known| {
        if known.is_empty() {
            known.resize(KEPT, Entry::default());
        }
        let e = &mut known[at];
        if (e.index, e.generation, e.frees) == (index, generation, frees) {
            return (e.len != 0).then_some((e.host, e.len));
        }
        let (found, existed) = if super::ei_flush_fast::enabled() {
            look_up_checked(record)
        } else {
            let f = look_up(record);
            let e = f.is_none() && !kind0 && super::stamp_trace::once() && crate::descriptor::view_of_record(record).is_some();
            (f, e)
        };
        // A shape that is not there yet may come; one that names no bytes (an image) stays as it is.
        if found.is_some()
            || kind0
            || (existed && (super::ei_flush_fast::enabled() || super::stamp_trace::once()))
        {
            let (host, len) = found.unwrap_or_default();
            *e = Entry { index, generation, frees, host, len };
        }
        // A view of no bytes is in no range.
        found.filter(|&(_, len)| len != 0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::View;

    const _: () = assert!(KEPT == 1 << (64 - 53));

    fn record(view: View) -> [u32; 3] {
        let mut slot = [0u64; 5];
        let at = (slot.as_mut_ptr() as u64 + 31) & !31;
        let at = if at + 32 <= slot.as_ptr() as u64 + 40 { at } else { slot.as_ptr() as u64 };
        crate::descriptor::test_record(at, view);
        // SAFETY: the record was just written there.
        unsafe { (at as *const [u32; 3]).read_unaligned() }
    }

    #[test]
    fn the_remembered_bytes_are_the_looked_up_ones() {
        let _serial = crate::test_serial::lock();
        let buffers: Vec<_> = (1..40).map(|n| crate::resource::test_buffer(n * 256)).collect();
        let mut all = Vec::new();
        for i in 0..6_000u64 {
            let address = 0x73_0000_0000 + i * 0x140;
            all.push(record(match i % 3 {
                0 => View::Constant(address & !0xff, 256 * (1 + i as u32 % 9)),
                1 => super::super::stamp_trace::trace_bench::placed(i % 2 == 0, address, 1 + i as u32 % 60),
                _ => View::Shader(buffers[i as usize % buffers.len()] as usize, None),
            }));
        }
        all.push([0; 3]);
        all.push([1, 2, 3]);
        let mut some = 0;
        for _ in 0..2 {
            for &r in &all {
                let want = look_up(r).filter(|&(_, len)| len != 0);
                some += usize::from(want.is_some());
                assert_eq!(resolve(r), want, "{r:x?}");
                assert_eq!(resolve(r), want, "again {r:x?}");
            }
        }
        assert_eq!(some, 12_000);
    }

    #[test]
    fn a_released_resource_is_forgotten() {
        let _serial = crate::test_serial::lock();
        let buffer = crate::resource::test_buffer(4096);
        let old = record(View::Shader(buffer as usize, None));
        assert_eq!(resolve(old).map(|r| r.1), Some(4096));
        crate::descriptor::forget(buffer as usize);
        assert_eq!(resolve(old), None);
        let new = record(View::Shader(buffer as usize, None));
        assert_eq!(resolve(new).map(|r| r.1), Some(4096));
        assert_eq!(resolve(old), None);
        crate::descriptor::forget(buffer as usize);
    }
}
