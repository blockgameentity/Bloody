//! The address an Xid 31 line names, and what it actually is.
//!
//! NVIDIA reports an MMU fault as a word whose **low 32 bits are a page
//! index** and whose high bits are the engine's own: the fault probe's store to
//! `0xdead0000` appears in this boot's kernel log as
//! `faulted @ 0x1813fe_000dead0`, and `0xdead0000 >> 12` is exactly the low
//! dword, `0x000dead0`. The high dword (`0x1813fe`) is not part of the address:
//! shifted as if it were, the page overflows 64 bits.
//!
//! So the title's `0x1813f8_009262ff` is the page `0x009262ff`, the bytes at
//! `0x9262ff000` -- 36.6 GiB up, not the `0x1813f800_00926000` a reader of the
//! printed form would work out. Every note on this fault has quoted the printed
//! form and concluded "a small offset from a stable base"; the conclusion is
//! unchanged (still a title word used as a pointer), but the number to go
//! looking for in title memory is this one.

/// The page an MMU fault line names: `None` for a line with no
/// `faulted @ 0x`, or for digits that do not parse.
///
/// Answers `(the reported word, the page index, the byte address)`.
pub fn mmu_fault_page(line: &str) -> Option<(u64, u32, u64)> {
    let rest = &line[line.find("faulted @ 0x")? + "faulted @ 0x".len()..];
    let digits: String = rest
        .chars()
        .take_while(|c| c.is_ascii_hexdigit() || *c == '_')
        .filter(|c| *c != '_')
        .collect();
    let reported = u64::from_str_radix(&digits, 16).ok()?;
    // The low dword is the index; the high bits are the engine's. The
    // underscore the driver prints sits wherever it likes (6 or 7 digits in),
    // so it is not what splits them.
    let index = reported as u32;
    Some((reported, index, u64::from(index) << 12))
}

/// The line with the page it names spelled out, or the line unchanged.
///
/// Appended, not replaced: the driver's own digits are what a reader compares
/// against another report, and the page is what they search for in title
/// memory. A fault at page zero has no address to add, so it is left alone.
pub fn with_page(line: &str) -> String {
    match mmu_fault_page(line) {
        Some((_, index, page)) if index != 0 => {
            format!("{line} (page {index:#x} -> {page:#x})")
        }
        _ => line.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The probe's own fault: the store went to `0xdead0000` and the driver
    /// reported `0x1813fe_000dead0`.
    const PROBE: &str = "Dec 05 02:01:52 desktop kernel: NVRM: Xid (PCI:0000:01:00): 31, pid=242202, name=device::fault::, channel 0x00000062, intr 00000000. MMU Fault: ENGINE GRAPHICS GPC2 UNRECOGNIZED_CLIENT faulted @ 0x1813fe_000dead0. Fault is of type UNRECOGNIZED_FAULT UNRECOGNIZED_ACCESS_TYPE";

    /// The known-good pair is the whole point: the probe stored at a known
    /// address, so its line says what the encoding is.
    #[test]
    fn the_probes_own_fault_decodes_to_the_page_it_stored_into() {
        let (reported, index, page) = mmu_fault_page(PROBE).expect("the line names an address");
        assert_eq!(
            reported, 0x1813fe_000dead0,
            "the digits as the driver printed them"
        );
        assert_eq!(
            index,
            0xdead_0000 >> 12,
            "the low dword is the store's page index"
        );
        assert_eq!(
            page, 0xdead_0000,
            "back to the byte address the shader stored into"
        );
    }

    /// The title's fault, quoted in AGENTS.md and README.
    #[test]
    fn the_titles_fault_is_the_page_at_0x9262ff000() {
        let line = "x NVRM: Xid (PCI:0000:01:00): 31, MMU Fault: ENGINE GRAPHICS faulted @ 0x1813f8_009262ff. Fault is of type UNRECOGNIZED_FAULT";
        let (_, index, page) = mmu_fault_page(line).expect("it names one");
        assert_eq!(index, 0x0092_62ff);
        assert_eq!(page, 0x9_262f_f000, "36.6 GiB, not the 0x1813f8_ base");
    }

    /// Anything that is not an MMU fault is left exactly as it was: an Xid 109
    /// has no address, and a report must not invent one.
    #[test]
    fn a_line_without_an_address_is_untouched() {
        let ctx = "NVRM: Xid (PCI:0000:01:00): 109, pid=1, name=vulkan-init, channel 0x21, errorString CTX SWITCH TIMEOUT";
        assert!(mmu_fault_page(ctx).is_none());
        assert_eq!(with_page(ctx), ctx);
        assert_eq!(with_page(""), "");
        assert_eq!(with_page("faulted @ 0xzz"), "faulted @ 0xzz");
        // Page zero names no bytes: nothing to add, and nothing invented.
        assert_eq!(
            with_page("faulted @ 0x1813f8_00000000"),
            "faulted @ 0x1813f8_00000000"
        );
    }

    #[test]
    fn the_page_is_appended_beside_the_drivers_own_digits() {
        let shown = with_page(PROBE);
        assert!(shown.starts_with(PROBE), "the driver's line is kept whole");
        assert!(shown.ends_with("(page 0xdead0 -> 0xdead0000)"), "{shown}");
    }
}
