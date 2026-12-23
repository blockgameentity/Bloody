//! Address-keyed witnesses of indexed heap slots and the frame refresh of texture witnesses (split from `stamp_witness`).
//!
//! **Indexed slots** (`VICTORY_WITNESS_INDEXED=1`; off since w201: addr_record 4.35M vs addr_skip 1.64M,
//! table_stamp 10.1 -> 12.3 us/call live, the title revisits too few indexed slots; default = refused as before). w199: `stamp_witness.indexed` 16.4M =
//! 8.19M slot visits that `skip` refused and 8.19M that `record` refused, 27 % of the 30.0M visits of a plain load (the other
//! counters add up to it: skip 8.18M, miss 13.63M). They are table slots inside the resource heap that no table fill marked
//! transient (`heap_transient`): persistent descriptors a table scan walks, and slots past the 256 a fill marks. Each is a
//! memo hit that also notes the slot in `stamp_index` / `heap_owners`, so a witness keyed by the slot's *bytes* (which a copy
//! made elsewhere matches, `13e37dfb`) cannot answer it. A witness keyed by the bytes *and the slot's address* can: the note
//! it would make is the one the stamp of this very slot made when the witness was made, and the notes go away only when
//! - an import is retired or moved (`stamp_index::retired`; every caller bumps `stamp_memo::gens_now`, so the witness's
//!   `world` no longer matches),
//! - a texture is evicted or retired (`heap_owners::reopen_for`, always after `made::retire`, whose `bump_texture` moves
//!   the key's epoch, which every witness of that texture checks),
//! - the heap is replaced or released (`heap_transient::reset`: its [`heap_transient::epoch`] is kept in the witness),
//! - the slot's words change (the digest is of all 32 bytes).
//!
//! The digest mixes the address in, so an indexed slot looks up only witnesses made at its own address (the flag is checked
//! too, against a collision with a bytes-keyed digest); a bytes-keyed witness never answers an indexed slot.
//!
//! **Frame refresh** (`VICTORY_WITNESS_REFRESH`, default on; `=0` = a witness of an earlier frame is a miss). A texture
//! witness (a record with a texture key: the memo's frame rule) was valid only in the frame it was made in, so the first
//! sight of each placed texture each frame on each thread missed, went the memo's way and made the witness again. The memo
//! answers that first stamp of a frame by touching the texture (`stamp_memo_policy::refresh_frame`) unless the texture is
//! volatile or has a remake pending; a witness hit does the same touch from its own keys and is then of this frame.

#[cfg(test)]
use std::cell::Cell;

#[cfg(test)]
thread_local! {
    /// Tests and benches: `Some(on)` overrides `VICTORY_WITNESS_INDEXED` on this thread.
    pub(in crate::list) static TEST_INDEXED: Cell<Option<bool>> = const { Cell::new(None) };
    /// The same for `VICTORY_WITNESS_REFRESH`.
    pub(in crate::list) static TEST_REFRESH: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cold]
fn init_indexed(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_WITNESS_INDEXED").is_some_and(|v| v == "1");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Whether indexed heap slots get address-keyed witnesses.
#[inline]
pub(super) fn indexed_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_INDEXED.with(Cell::get) {
        return on;
    }
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_indexed(&ON),
    }
}

#[cold]
fn init_refresh(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_WITNESS_REFRESH").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Whether a texture witness of an earlier frame is answered by touching the texture.
#[inline]
pub(super) fn refresh_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_REFRESH.with(Cell::get) {
        return on;
    }
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_refresh(&ON),
    }
}

/// The digest of the indexed slot at `slot` holding bytes of digest `bytes`: both in one 64-bit mix.
#[inline]
pub(super) fn keyed(bytes: u64, slot: u64) -> u64 {
    let mut h = (slot >> 5).wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ bytes;
    h = (h ^ (h >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h ^ (h >> 29)) | 1
}
