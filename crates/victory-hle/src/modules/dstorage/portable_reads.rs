//! How the portable queue's reads went: a failed read is only an error
//! status the title polls, so a title waiting on one looks merely idle.

use std::sync::atomic::{AtomicU64, Ordering};

static DONE: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);

/// Counts one read; a failed one is said (bounded), and the running totals at
/// powers of two and every 4096 reads.
pub(super) fn note_read(options: u64, source: u64, destination: u64, res: Result<(), i32>) {
    let total = DONE.fetch_add(1, Ordering::Relaxed) + 1;
    if let Err(hr) = res {
        let failed = FAILED.fetch_add(1, Ordering::Relaxed) + 1;
        if failed <= 16 || failed.is_power_of_two() {
            let (hr, options) = (format!("{:#010x}", hr as u32), format!("{options:#x}"));
            tracing::warn!(failed, hr, options, source, destination, "dstorage(portable): a read failed");
        }
    }
    if total.is_power_of_two() || total.is_multiple_of(4096) {
        let failed = FAILED.load(Ordering::Relaxed);
        tracing::info!(reads = total, failed, "dstorage(portable): reads so far");
    }
}
