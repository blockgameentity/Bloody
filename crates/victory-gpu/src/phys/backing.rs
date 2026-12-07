//! Physical backing signatures for `PhysCache` alias deduplication,
//! supporting both single contiguous `PhysRun` ranges and multi-page
//! scattered `XMemMapPhysicalPagesScatter` mappings.

use std::sync::Arc;

use super::{LOOKUP, PhysRun, RunLookup};

const PAGE: u64 = 64 << 10;

/// Physical identity of `[address, address + len)` in XMem physical pages.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) enum PhysBacking {
    /// Entire texture lies inside one contiguous run at `(backing, offset)`.
    Contiguous { backing: u64, offset: u64 },
    /// Texture spans multiple non-contiguous or scattered 64 KiB runs; stores
    /// exact `(backing, page_offset)` per 64 KiB page plus byte offset in page 0.
    Scatter {
        first_offset: u32,
        pages: Arc<[(u64, u64)]>,
    },
}

/// Resolves the physical backing signature of `[address, address + len)` using `lookup`.
pub(super) fn backing_of_with(lookup: RunLookup, address: u64, len: u64) -> Option<PhysBacking> {
    if len == 0 {
        return None;
    }
    let end = address.checked_add(len)?;
    let first_run = lookup(address)?;
    let first_end = first_run.va.checked_add(first_run.len)?;
    if address >= first_run.va && end <= first_end {
        return Some(PhysBacking::Contiguous {
            backing: first_run.backing,
            offset: first_run.offset + (address - first_run.va),
        });
    }
    let mut pages = Vec::new();
    let first_offset = (address & (PAGE - 1)) as u32;
    let mut cur = address & !(PAGE - 1);
    let mut current: Option<PhysRun> = Some(first_run);
    while cur < end {
        let r = match current.take() {
            Some(r) if cur >= r.va && cur < r.va.saturating_add(r.len) => r,
            _ => lookup(cur)?,
        };
        let r_end = r.va.checked_add(r.len)?;
        if cur < r.va || r_end <= cur {
            return None;
        }
        if r_end < end && !r_end.is_multiple_of(PAGE) {
            return None;
        }
        let limit = r_end.min(end);
        while cur < limit {
            pages.push((r.backing, r.offset + (cur - r.va)));
            cur = cur.checked_add(PAGE)?;
        }
    }
    Some(PhysBacking::Scatter {
        first_offset,
        pages: Arc::from(pages),
    })
}

/// Returns the physical backing identity of `[address, address + len)` if all
/// of its pages are backed in the title's XMem books.
pub(crate) fn backing_of(address: u64, len: u64) -> Option<PhysBacking> {
    backing_of_with(*LOOKUP.get()?, address, len)
}
