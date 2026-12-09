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

/// Every range in the import table, by address.
pub(crate) fn import_ranges() -> Vec<ImportRange> {
    super::IMPORTS
        .read()
        .iter()
        .map(|(r, &(buffer, device, offset))| ImportRange {
            base: r.start,
            len: r.end - r.start,
            buffer,
            device,
            offset,
        })
        .collect()
}
