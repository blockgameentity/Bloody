//! Prefetch for the batch scan of a root table (`VICTORY_STAMP_PREFETCH`, on; `=0` = none).
//!
//! The batch scan (`blood::scan_table_record_raw`) answers a table before the Rust loop is reached, so the stages
//! of `stamp_memo_prefetch` never ran on the default path. It takes the slots one after the other, and each hit is
//! a chain of loads from different arrays (control bytes, checks, a table entry's free count). In w309 and w313 a
//! third of the `stamp_table` samples of the job threads lay in that scan.
//!
//! The words of all slots are in the table already, so the first lines of every chain can be asked for at once,
//! before the scan sets itself up. Constant views are left out: runs answer ~93 % of them (`cbv_fast.run_hit`), not
//! the memo. A prefetch is a hint: it does not fault and changes no state, the scan checks everything as before.

use victory_blood::stamp_memo::{VIEW_TAG, record_key};

/// At most this many slots of a table (a title table holds ~11): beyond it the lines asked for first would wait
/// behind more misses than a core keeps in flight.
const SLOTS: usize = 16;

/// Tables shorter than this have nothing to overlap.
const MIN_SLOTS: usize = 3;

/// Calls `pull` with the words of each record the batch scan looks up in the memo and runs do not usually answer,
/// among the first [`SLOTS`]; ends where the scan ends, at the first slot that is neither empty nor a record.
/// Slots with their bit set in `skip_done` (`(bits, base)`) are skipped.
///
/// # Safety
/// `table_host..table_host + n_slots * 32` must be readable.
#[inline]
unsafe fn walk(
    table_host: u64,
    n_slots: usize,
    kind0: bool,
    skip_done: Option<(&[u64; 4], usize)>,
    mut pull: impl FnMut([u32; 3]),
) {
    if n_slots < MIN_SLOTS {
        return;
    }
    for i in 0..n_slots.min(SLOTS) {
        if let Some((bits, base)) = skip_done {
            let abs = base + i;
            if (bits[abs >> 6] >> (abs & 63)) & 1 != 0 {
                continue;
            }
        }
        // SAFETY: `i < n_slots`.
        let words = unsafe { ((table_host + i as u64 * 32) as *const [u32; 3]).read_unaligned() };
        if words[0] != VIEW_TAG {
            if words == [0; 3] {
                continue;
            }
            return;
        }
        match words[2] >> 30 {
            0 if kind0 => pull(words),
            2 => pull(words),
            _ => {}
        }
    }
}

/// Asks for the memo lines (and free counts) the batch scan of this table reads first.
///
/// # Safety
/// `table_host..table_host + n_slots * 32` must be readable.
#[inline]
pub(super) unsafe fn table(table_host: u64, n_slots: usize) {
    // SAFETY: the caller's.
    unsafe { table_skip(table_host, n_slots, None) };
}

/// [`table`], skipping slots already stamped by `low_pass` (`skip_done = Some((done_bits, first))`).
///
/// # Safety
/// `table_host..table_host + n_slots * 32` must be readable, and `first + n_slots <= 256` when `skip_done` is `Some`.
#[inline]
pub(super) unsafe fn table_skip(table_host: u64, n_slots: usize, skip_done: Option<(&[u64; 4], usize)>) {
    if !super::prefetch::enabled() {
        return;
    }
    let kind0 = super::kind0_enabled();
    super::blood::with_memo(|memo| {
        // SAFETY: the caller's.
        unsafe {
            walk(table_host, n_slots, kind0, skip_done, |words| {
                memo.prefetch_key(record_key(words[1], words[2]));
                if words[2] >> 30 == 0 {
                    crate::descriptor::prefetch_frees(words[1]);
                }
            });
        }
    });
}

/// [`table_skip`] using an already-borrowed [`victory_blood::stamp_memo::BloodStampMemo`],
/// avoiding a second `BLOOD_TLS` lookup and `RefCell` borrow.
///
/// # Safety
/// `table_host..table_host + n_slots * 32` must be readable, and `first + n_slots <= 256` when `skip_done` is `Some`.
#[inline]
pub(super) unsafe fn table_skip_memo(
    memo: &victory_blood::stamp_memo::BloodStampMemo,
    table_host: u64,
    n_slots: usize,
    skip_done: Option<(&[u64; 4], usize)>,
) {
    if !super::prefetch::enabled() {
        return;
    }
    let kind0 = super::kind0_enabled();
    // SAFETY: the caller's.
    unsafe {
        walk(table_host, n_slots, kind0, skip_done, |words| {
            memo.prefetch_key(record_key(words[1], words[2]));
            if words[2] >> 30 == 0 {
                crate::descriptor::prefetch_frees(words[1]);
            }
        });
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "stamp_memo_ahead_tests.rs"]
mod tests;
