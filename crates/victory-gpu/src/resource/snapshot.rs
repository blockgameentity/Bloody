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

/// The parts of title range `start..end` an import holds, clipped to it and in address order: a
/// host-pointer import pinned those pages when it was made, so whoever empties the range must
/// write zeros into them in place (`remap::pinned_for_decommit`). A window of a device-local
/// placement is in the table too; the caller brings it home first.
pub(crate) fn imported_spans(start: u64, end: u64) -> Vec<(u64, u64)> {
    use std::sync::atomic::Ordering::Acquire;
    if end <= start
        || end <= super::IMPORT_MIN.load(Acquire)
        || start >= super::IMPORT_MAX.load(Acquire)
    {
        return Vec::new();
    }
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (r, _) in super::IMPORTS.read().overlapping(&(start..end)) {
        let (lo, hi) = (r.start.max(start), r.end.min(end));
        match out.last_mut() {
            Some((at, len)) if *at + *len == lo => *len += hi - lo,
            _ => out.push((lo, hi - lo)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering::Release;

    /// A decommit asks which of its bytes an import holds: only the overlap, clipped, with
    /// imports that continue each other joined, and nothing for a range no import touches.
    #[test]
    fn imported_spans_are_the_clipped_overlap() {
        let _serial = crate::test_serial::lock();
        // Addresses no other test uses.
        let (a, len) = (0x7b00_0000_0000u64, 1u64 << 16);
        super::super::devmem_publish(a, len, 1, 0x3000_0000, 0);
        super::super::devmem_publish(a + len, len, 2, 0x4000_0000, 0);
        super::super::devmem_publish(a + 4 * len, len, 3, 0x5000_0000, 0);
        super::super::IMPORT_MIN.fetch_min(a, Release);
        super::super::IMPORT_MAX.fetch_max(a + 5 * len, Release);
        let spans = super::imported_spans(a + 0x1000, a + 4 * len + 0x2000);
        assert_eq!(spans, vec![(a + 0x1000, 2 * len - 0x1000), (a + 4 * len, 0x2000)]);
        assert!(super::imported_spans(a + 2 * len, a + 4 * len).is_empty(), "the gap");
        for k in [0, 1, 4] {
            super::super::devmem_retract(a + k * len, len, true);
        }
        assert!(super::imported_spans(a, a + 5 * len).is_empty(), "retired");
    }
}

/// Resolve a capture read only if the live backing still agrees with the stamped device address.
/// Never import or touch the title pages here. A shadow may have made them inaccessible.
pub(crate) fn stamped_span(host: u64, device: u64) -> Option<(u64, u64, u64)> {
    use crate::phys::vram_tiles;
    if device == 0 {
        return None;
    }
    if vram_tiles::is_window_bda(device) {
        let room = vram_tiles::device_room(host)?;
        let (buffer, offset) = vram_tiles::sparse_place_for(host, room)?;
        return vram_tiles::covers_view(host, device, room).then_some((buffer, offset, room));
    }
    if let Some((r, &(buffer, base))) = super::MIRRORS.read().get_key_value(&host) {
        let delta = host - r.start;
        return (base.checked_add(delta)? == device).then_some((buffer, delta, r.end - host));
    }
    let imports = super::IMPORTS.read();
    let (r, &(buffer, base, offset)) = imports.get_key_value(&host)?;
    let delta = host - r.start;
    (base.checked_add(delta)? == device).then_some((buffer, offset.checked_add(delta)?, r.end - host))
}

#[test]
fn capture_requires_the_stamped_backing_and_stops_at_its_end() {
    let _serial = crate::test_serial::lock();
    let host = 0x7b17_8000_0000;
    super::devmem_publish(host, 0x3000, 7, 0x34560000, 0x40);
    assert_eq!(stamped_span(host + 0x200, 0x34560200), Some((7, 0x240, 0x2e00)));
    assert_eq!(stamped_span(host + 0x200, 0x34560000), None);
    super::devmem_retract(host, 0x3000, true);
    assert_eq!(stamped_span(host + 0x200, 0x34560200), None);
}
