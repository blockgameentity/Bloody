//! What a memo hit may skip: the frame refresh of a texture record, the heap scan's use of the memo, and
//! the residency touch (split from `stamp_memo`).

#[cfg(test)]
use std::cell::Cell;

use super::Memo;
#[cfg(test)]
use super::{TEST_HEAP, TEST_REFRESH, TEST_TOUCH, TOUCHED};

/// Whether the first stamp of a frame may be answered by touching the texture's image, as
/// `table_shared` does for a cached table, instead of going the whole way
/// (`VICTORY_STAMP_MEMO_REFRESH`, on; `=0` = the whole stamp). The owner's image must still exist;
/// a texture the CPU may rewrite in place (`volatile`, kind 0 included) and one with a remake
/// pending are the whole stamp's.
pub(super) fn refresh_frame(m: &Memo) -> bool {
    #[cfg(test)]
    if TEST_REFRESH.with(Cell::get) == Some(false) {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| !std::env::var_os("VICTORY_STAMP_MEMO_REFRESH").is_some_and(|v| v == "0")) {
        return false;
    }
    if m.volatile || m.keys.iter().any(|&k| k != 0 && crate::target::is_remake_pending(k)) {
        return false;
    }
    let owner = if m.keys[1] != 0 { m.keys[1] } else { m.keys[0] };
    if m.keys[1] != 0 {
        touch(m.keys[0]);
    }
    touch(owner)
}

/// Whether the heap scan's stamps (`stamp_heap`) may be answered from the memo too (`VICTORY_STAMP_MEMO_HEAP=1`, off).
/// A heap slot a copy of an earlier record, or stamped again after a retire, then skips the whole stamp.
pub(in crate::list) fn heap_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HEAP.with(Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STAMP_MEMO_HEAP").is_some_and(|v| v == "1"))
}

/// `target::touch`; tests answer for it (no image is made there): `Some(answer)`, touches counted.
pub(super) fn touch(key: usize) -> bool {
    #[cfg(test)]
    if let Some(answer) = TEST_TOUCH.with(Cell::get) {
        TOUCHED.with(|t| t.set(t.get() + 1));
        return answer;
    }
    crate::target::touch(key)
}
