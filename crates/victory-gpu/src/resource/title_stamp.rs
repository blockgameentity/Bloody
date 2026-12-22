//! `VICTORY_TITLE_ADDR=1` (off): a buffer view whose answer is a plain host import is stamped with its title
//! address (tagged), and the shader takes the device address from a table (`victory_vulkan::title_pages`)
//! this module keeps in step with [`IMPORTS`](super::IMPORTS).
//!
//! The rule that keeps it sound (`docs/status/table-stamp-structural-2026-12-22.md`):
//! - an entry is written only while the import table, held for reading, maps the whole granule there;
//! - a change of the import table queues a [`Refresh`] on the retire list of `crate::remap`, so it runs when
//!   the GPU work from before the change has drained: that work may still read the old entry, and the retire
//!   list keeps the old memory listed in the pointer guard just as long;
//! - whatever a reader finds, the guard checks the translated address like any other.

use std::ops::Range;

use parking_lot::Mutex;
use victory_shader::emit::TITLE_ADDR_TAG;
use victory_vulkan::title_pages::{GRANULE, TitleTable};

use super::IMPORTS;

/// Device-local windows published into the import table (`devmem_publish`): never tagged, their memory has
/// owners of its own.
static WINDOWS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// Tests: a table in place of the run's.
    static TEST_TABLE: std::cell::Cell<Option<&'static TitleTable>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_test_table(table: Option<&'static TitleTable>) {
    TEST_TABLE.with(|c| c.set(table));
}

/// Features that read a stamped address back on the host, or write it to a file another process reads: with
/// any of them nothing is tagged, so none of them sees a tagged address.
const HOST_READERS: &[&str] = &[
    "VICTORY_CAPTURE",
    "VICTORY_FRAME_DUMP",
    "VICTORY_DUMP_VIEWS",
    "VICTORY_DUMP_BUFFER",
    "VICTORY_DESC_TRACE",
    "VICTORY_STAMP_VERIFY",
    "VICTORY_DUMP_IMAGES",
    "VICTORY_PLACEMENT_KERNELS",
    "VICTORY_SHADOW_SCRATCH_KERNELS",
    "VICTORY_TRACE_TABLE_BYTES",
    "VICTORY_REPAIR_SMALL_STAMP",
];

/// The table in use, `None` when nothing is tagged.
fn active() -> Option<&'static TitleTable> {
    if let Some(t) = TEST_TABLE.with(std::cell::Cell::get) {
        return Some(t);
    }
    let table = victory_vulkan::title_pages::installed()?;
    static READ_BACK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let read_back = *READ_BACK.get_or_init(|| {
        let found = HOST_READERS.iter().find(|v| std::env::var_os(v).is_some());
        if let Some(v) = found {
            tracing::warn!(switch = v, "VICTORY_TITLE_ADDR: nothing is tagged, this switch reads stamped addresses");
        }
        found.is_some()
    });
    (!read_back).then_some(table)
}

/// The word to stamp at `+16` for the buffer view `title .. title + len` whose device address is `device`:
/// the tagged title address when a plain import covers its whole granules and answers `device`, else
/// `device` itself.
pub(crate) fn word(title: u64, device: u64, len: u64) -> u64 {
    let Some(table) = active() else { return device };
    let len = len.max(1);
    // Held over the write of the entries: a retire cannot slip between the question and the write.
    let imports = IMPORTS.read();
    let Some((range, &(_, at_start, _))) = imports.get_key_value(&title) else { return device };
    if at_start.wrapping_add(title - range.start) != device {
        return device;
    }
    if WINDOWS.lock().iter().any(|&(s, e)| s < title.saturating_add(len) && e > title) {
        return device;
    }
    table.publish(range, at_start, title, len).unwrap_or(device)
}

/// Whether the slot word `stamped` stands for the device address `device` (a tagged word whose entry says
/// so). A stamp that finds it has nothing to write.
pub(crate) fn stands_for(stamped: u64, device: u64) -> bool {
    stamped & TITLE_ADDR_TAG != 0 && device != 0 && active().is_some_and(|t| t.translate(stamped) == device)
}

/// The import table is about to change over `range`: entries there are brought up to date once the GPU work
/// from before has drained. Called with the table held for writing.
pub(crate) fn changing(range: Range<u64>) {
    let Some(table) = active() else { return };
    let was = table.entries(&range);
    if !was.is_empty() {
        crate::remap::retire(Box::new(Refresh { table, was }));
    }
}

/// `va .. va + len` is (`on`) or no longer is a device-local window.
pub(crate) fn window(va: u64, len: u64, on: bool) {
    if active().is_none() {
        return;
    }
    let mut windows = WINDOWS.lock();
    let end = va.saturating_add(len);
    windows.retain(|&(s, e)| (s, e) != (va, end));
    if on {
        windows.push((va, end));
    }
}

/// What a change of the import table leaves to do, run when it is dropped by the retire list: the entries as
/// they were at the change follow the map, or go. One published since is a later change's business: its memory
/// is held for longer.
struct Refresh {
    table: &'static TitleTable,
    was: Vec<(u64, u32)>,
}

impl Drop for Refresh {
    fn drop(&mut self) {
        // Never blocks (the retire list is emptied on the submission path): busy = later.
        let Some(imports) = IMPORTS.try_read() else {
            crate::remap::retire(Box::new(Refresh { table: self.table, was: std::mem::take(&mut self.was) }));
            return;
        };
        for &(at, was) in &self.was {
            let now = imports
                .get_key_value(&at)
                .and_then(|(range, &(_, at_start, _))| (range.end - at >= GRANULE).then(|| at_start + (at - range.start)));
            self.table.replace(at, was, now);
        }
    }
}

#[cfg(test)]
#[path = "title_stamp_tests.rs"]
mod tests;
