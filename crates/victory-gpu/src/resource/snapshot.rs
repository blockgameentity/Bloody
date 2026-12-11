//! A read-only listing of the imported title ranges, for a frame capture.

/// One imported range of title memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ImportRange {
    /// The title address of the range's first byte.
    pub base: u64,
    pub len: u64,
    /// The raw `VkBuffer` the range was imported as.
    pub buffer: u64,
    /// The device address of the range's first byte.
    pub device: u64,
    /// Where the range starts inside `buffer`.
    pub offset: u64,
}

/// Every range in the import table, then every mirrored heap (our own memory with a buffer over
/// it: `CopyBufferRegion` and vertex binds resolve into them through `device_span`, so a frame
/// that copies into one names its buffer), by address.
pub(crate) fn import_ranges() -> Vec<ImportRange> {
    let mut out: Vec<ImportRange> = super::IMPORTS
        .read()
        .iter()
        .map(|(r, &(buffer, device, offset))| ImportRange {
            base: r.start,
            len: r.end - r.start,
            buffer,
            device,
            offset,
        })
        .collect();
    if std::env::var("VICTORY_CAPTURE_MIRRORS").map_or(true, |v| v != "0") {
        out.extend(super::MIRRORS.read().iter().map(|(r, &(buffer, device))| ImportRange {
            base: r.start,
            len: r.end - r.start,
            buffer,
            device,
            offset: 0,
        }));
        out.sort_by_key(|r| r.base);
    }
    out
}

/// Copies `buf.len()` bytes at `at` out of a live mirrored heap, or false when `at..` is not
/// wholly inside one. A mirror in device-local host-visible memory (ReBAR) is a driver mapping
/// `process_vm_readv` cannot read; the read lock keeps it mapped while copying (`Memory::drop`
/// removes the range under the write lock before the memory goes).
pub(crate) fn read_mirror(at: u64, buf: &mut [u8]) -> bool {
    let table = super::MIRRORS.read();
    let Some((range, _)) = table.get_key_value(&at) else { return false };
    if at.saturating_add(buf.len() as u64) > range.end {
        return false;
    }
    // SAFETY: `at..at + len` lies in a mirrored heap's live mapping, held by the read lock.
    unsafe { std::ptr::copy_nonoverlapping(at as *const u8, buf.as_mut_ptr(), buf.len()) };
    true
}
