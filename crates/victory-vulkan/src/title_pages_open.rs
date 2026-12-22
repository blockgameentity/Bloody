//! The device half of [`crate::title_pages`]: its memory, and its address in the guard header.

use std::sync::atomic::AtomicU32;

use victory_shader::emit::TITLE_PAGES_HEADER_AT;

use crate::title_pages::{BYTES, ENTRIES, TitleTable};

/// With `VICTORY_TITLE_ADDR=1`, makes the table (host-visible and, on this driver, device-local: the mapping
/// the host writes is the one the shader reads), installs it and writes its address into the guard header at
/// `header`.
/// A failure leaves the header word 0 and no table: every stamp stays a device address.
pub(crate) fn open(device: &crate::device::Device, header: usize) {
    if std::env::var_os("VICTORY_TITLE_ADDR").is_some_and(|v| v == "1")
        && let Err(e) = make(device, header)
    {
        tracing::warn!(%e, "VICTORY_TITLE_ADDR: no title table, every stamp is a device address");
    }
}

fn make(device: &crate::device::Device, header: usize) -> Result<(), String> {
    // SAFETY: the device is live; the heap is never freed (forgotten below).
    let heap = unsafe { device.heap(crate::resource::Class::Upload, BYTES)? };
    let (Some(address), Some(at)) = (heap.address(), heap.pointer()) else {
        return Err("the title table heap is not addressable or not mapped".into());
    };
    std::mem::forget(heap);
    // SAFETY: a fresh mapping of BYTES, page-aligned, never freed; only this table writes it.
    let words = unsafe {
        std::ptr::write_bytes(at.as_ptr().cast::<u8>(), 0, BYTES as usize);
        std::slice::from_raw_parts(at.as_ptr().cast::<AtomicU32>(), ENTRIES)
    };
    crate::title_pages::install(TitleTable::new(words, address));
    // SAFETY: inside the guard header (`TITLE_PAGES_HEADER_AT + 8 <= 256`), 8-aligned.
    unsafe { std::ptr::write_volatile((header + TITLE_PAGES_HEADER_AT as usize) as *mut u64, address.to_le()) };
    tracing::info!(address = format_args!("{address:#x}"), bytes = BYTES, "VICTORY_TITLE_ADDR: the title table is published");
    Ok(())
}
