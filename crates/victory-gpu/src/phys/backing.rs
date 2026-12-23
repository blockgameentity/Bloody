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
    let first_page = address & !(PAGE - 1);
    let est_pages = (end.saturating_sub(first_page).div_ceil(PAGE) as usize).min(1024);
    let mut pages = Vec::with_capacity(est_pages);
    let first_offset = (address & (PAGE - 1)) as u32;
    let mut cur = first_page;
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

impl PhysBacking {
    /// Calls `f` with every 64 KiB `(backing, page_aligned_offset)` touched by
    /// `span` bytes of this backing.
    pub(crate) fn for_each_page(&self, span: u64, mut f: impl FnMut((u64, u64))) {
        match self {
            PhysBacking::Contiguous { backing, offset } => {
                let first_page = offset & !(PAGE - 1);
                let end = offset.saturating_add(span.max(1));
                let mut cur = first_page;
                while cur < end {
                    f((*backing, cur));
                    match cur.checked_add(PAGE) {
                        Some(next) => cur = next,
                        None => break,
                    }
                }
            }
            PhysBacking::Scatter { pages, .. } => {
                for &(b, off) in pages.iter() {
                    f((b, off & !(PAGE - 1)));
                }
            }
        }
    }
}

/// Collects every backed 64 KiB `(backing, page_aligned_offset)` overlapping
/// `[address, end)`, stepping whole contiguous runs at once.
pub(super) fn pages_in_range_with(lookup: RunLookup, address: u64, end: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    if end <= address {
        return out;
    }
    let mut cur = address & !(PAGE - 1);
    while cur < end {
        let Some(r) = lookup(cur) else {
            match cur.checked_add(PAGE) {
                Some(next) => cur = next,
                None => break,
            }
            continue;
        };
        let Some(r_end) = r.va.checked_add(r.len) else {
            break;
        };
        if cur < r.va || r_end <= cur {
            match cur.checked_add(PAGE) {
                Some(next) => cur = next,
                None => break,
            }
            continue;
        }
        let limit = r_end.min(end);
        let run_pages = (limit.saturating_sub(cur).div_ceil(PAGE) as usize).min(4096);
        out.reserve(run_pages);
        while cur < limit {
            out.push((r.backing, (r.offset + (cur - r.va)) & !(PAGE - 1)));
            match cur.checked_add(PAGE) {
                Some(next) => cur = next,
                None => break,
            }
        }
    }
    out
}

#[inline]
fn lookup_fn() -> Option<RunLookup> {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static CACHED: AtomicUsize = AtomicUsize::new(0);
    let ptr = CACHED.load(Relaxed);
    if ptr != 0 {
        // SAFETY: `CACHED` is only ever written with a valid `RunLookup` function pointer cast to `usize`.
        return Some(unsafe { std::mem::transmute::<usize, RunLookup>(ptr) });
    }
    init_lookup_fn(&CACHED)
}

#[cold]
fn init_lookup_fn(cached: &std::sync::atomic::AtomicUsize) -> Option<RunLookup> {
    let f = *LOOKUP.get()?;
    cached.store(f as usize, std::sync::atomic::Ordering::Relaxed);
    Some(f)
}

/// Returns every backed 64 KiB `(backing, page_aligned_offset)` overlapping `[start, end)`.
pub(crate) fn pages_in_range(start: u64, end: u64) -> Vec<(u64, u64)> {
    let Some(lookup) = lookup_fn() else {
        return Vec::new();
    };
    pages_in_range_with(lookup, start, end)
}

/// Returns the `(backing, page_aligned_offset)` of the single 64 KiB physical
/// page shown at `address`, if backed in the title's XMem books.
#[cfg(test)]
pub(super) fn page_at_with(lookup: RunLookup, address: u64) -> Option<(u64, u64)> {
    let page_va = address & !(PAGE - 1);
    let r = lookup(page_va)?;
    let r_end = r.va.checked_add(r.len)?;
    if page_va < r.va || page_va >= r_end {
        return None;
    }
    Some((r.backing, (r.offset + (page_va - r.va)) & !(PAGE - 1)))
}

/// Returns the physical backing identity of `[address, address + len)` if all
/// of its pages are backed in the title's XMem books.
#[inline]
pub(crate) fn backing_of(address: u64, len: u64) -> Option<PhysBacking> {
    backing_of_with(lookup_fn()?, address, len)
}
