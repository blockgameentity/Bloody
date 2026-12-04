//! Windows virtual-memory semantics as pure bookkeeping: the table behind
//! `VirtualAlloc`, `VirtualFree`, `VirtualProtect` and `VirtualQuery`.
//!
//! The syscalls belong to [`crate::sys`]; what is decided here is the part a
//! title can observe — where a reservation may start, which pages are
//! committed, what protection each one has, and how far a run of like pages
//! extends — so it is testable on any host, `cfg`-free.
//!
//! * A reservation's base is a multiple of [`GRANULARITY`]; sizes and
//!   sub-ranges are whole [`PAGE`]s.
//! * `MEM_RESERVE` alone is address space only. A committed page reads zero.
//! * `MEM_DECOMMIT` drops pages at once, and a later commit reads zero again.
//! * `MEM_TOP_DOWN` places the new reservation as high as it fits.

use bitvec::prelude::*;
use parking_lot::RwLock;
use slotmap::{SlotMap, new_key_type};

/// `SYSTEM_INFO.dwPageSize`.
pub const PAGE: u64 = 0x1000;
/// `SYSTEM_INFO.dwAllocationGranularity`.
pub const GRANULARITY: u64 = 0x1_0000;
/// `GetLargePageMinimum`.
pub const LARGE_PAGE: u64 = 0x20_0000;
/// `lpMinimumApplicationAddress`.
pub const LOWEST: u64 = 0x1_0000;
/// `lpMaximumApplicationAddress`.
pub const HIGHEST: u64 = 0x7FFF_FFFE_FFFF;

pub const PAGE_NOACCESS: u32 = 0x01;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_WRITECOPY: u32 = 0x08;
pub const PAGE_EXECUTE: u32 = 0x10;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
pub const PAGE_GUARD: u32 = 0x100;
pub const PAGE_NOCACHE: u32 = 0x200;
pub const PAGE_WRITECOMBINE: u32 = 0x400;

pub const MEM_COMMIT: u32 = 0x1000;
pub const MEM_RESERVE: u32 = 0x2000;
pub const MEM_DECOMMIT: u32 = 0x4000;
pub const MEM_RELEASE: u32 = 0x8000;
pub const MEM_FREE: u32 = 0x1_0000;
pub const MEM_PRIVATE: u32 = 0x2_0000;
pub const MEM_MAPPED: u32 = 0x4_0000;

/// Why a call was refused. The names are the Windows errors it answers with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RegionError {
    /// `ERROR_INVALID_PARAMETER`.
    #[error("invalid parameter")]
    InvalidParameter,
    /// `ERROR_INVALID_ADDRESS`.
    #[error("invalid address")]
    InvalidAddress,
    /// `ERROR_NOT_ENOUGH_MEMORY`.
    #[error("not enough memory")]
    NotEnoughMemory,
}

/// `MEMORY_BASIC_INFORMATION`, as title code reads it.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BasicInformation {
    pub base_address: u64,
    pub allocation_base: u64,
    pub allocation_protect: u32,
    pub partition_id: u16,
    pub region_size: u64,
    /// `MEM_COMMIT`, `MEM_RESERVE` or `MEM_FREE`.
    pub state: u32,
    /// `PAGE_*`; [`PAGE_NOACCESS`] while reserved.
    pub protect: u32,
    /// `MEM_PRIVATE`, `MEM_MAPPED` or `MEM_IMAGE`; 0 when free.
    pub kind: u32,
}

new_key_type! {
    /// A reservation's handle, stable across the removals of its neighbours.
    pub struct Region;
}

/// One reservation and the per-page state inside it.
///
/// The committed flags are a bitmap because a title reserves hundreds of
/// megabytes at a time and only ever asks about a page: one bit per 4 KiB is
/// 32 KiB per 128 MiB, against a byte per page.
struct Reservation {
    base: u64,
    size: u64,
    allocation_protect: u32,
    kind: u32,
    /// One bit per page: committed, or not.
    committed: BitVec,
    /// The protection of each *committed* page, by index within the
    /// reservation.
    ///
    /// A reservation is usually committed in a few runs rather than page by
    /// page, and a page that was never committed has no protection to keep,
    /// so this is filled as pages are committed: a reservation of a gigabyte
    /// that commits one page costs no more than that page. `committed` is
    /// still the source of truth for which pages exist.
    protect: std::collections::BTreeMap<usize, u32>,
}

impl Reservation {
    fn contains(&self, address: u64) -> bool {
        address >= self.base && address < self.base + self.size
    }

    fn end(&self) -> u64 {
        self.base + self.size
    }
}

/// Rounds `value` up to `to`; `None` on overflow.
fn round_up(value: u64, to: u64) -> Option<u64> {
    value.checked_add(to - 1).map(|v| v / to * to)
}

/// The reservations of one process, and the search for a free range.
///
/// `RwLock` from `parking_lot`, not `std`: this lock is taken on every
/// `VirtualQuery`, and the console's titles query in tight loops.
pub struct Table {
    inner: RwLock<Inner>,
}

impl Default for Table {
    fn default() -> Self {
        Self::new()
    }
}

impl Table {
    /// The one table a process has, which is the model Windows itself uses.
    ///
    /// A title's `VirtualAlloc` and its `VirtualQuery` must agree about the
    /// address space, so there is exactly one of these per process and the
    /// syscall layer takes it rather than making its own.
    pub fn process() -> &'static Table {
        static PROCESS: std::sync::OnceLock<Table> = std::sync::OnceLock::new();
        PROCESS.get_or_init(Table::new)
    }
}

struct Inner {
    reservations: SlotMap<Region, Reservation>,
    /// The reservations by base, ascending: the search structure for
    /// `VirtualQuery`.
    ///
    /// Without it every query is a linear scan of the slot map, and a title
    /// that stands up hundreds of reservations queries in a loop — the scan is
    /// the whole cost of a `VirtualQuery`, and it grows with the title's own
    /// allocations. Ordered by base it is a binary search, so the cost of a
    /// query stops depending on how much the title has reserved.
    by_base: Vec<(u64, Region)>,
    /// The lowest address a new bottom-up reservation is tried at.
    cursor: u64,
}

impl Inner {
    /// The reservation containing `address`.
    ///
    /// Reservations never overlap, so their bases are a total order: the one
    /// candidate is the last base that is `<= address`, and the answer is
    /// that reservation or nothing at all.
    fn find(&self, address: u64) -> Option<&Reservation> {
        let key = self.find_key(address)?;
        self.reservations.get(key)
    }

    /// The key of the reservation containing `address`, for the callers that
    /// need it mutable.
    fn find_key(&self, address: u64) -> Option<Region> {
        let at = self
            .by_base
            .partition_point(|(base, _)| *base <= address)
            .checked_sub(1)?;
        let (_, key) = self.by_base[at];
        self.reservations
            .get(key)
            .filter(|r| r.contains(address))
            .map(|_| key)
    }

    /// Puts a new reservation in both the map and the index.
    fn insert_reservation(&mut self, reservation: Reservation) -> u64 {
        let base = reservation.base;
        let key = self.reservations.insert(reservation);
        let at = self
            .by_base
            .partition_point(|(other, _)| *other < base);
        self.by_base.insert(at, (base, key));
        base
    }

    /// Takes a reservation out of both.
    fn remove_reservation(&mut self, key: Region) -> Option<Reservation> {
        let removed = self.reservations.remove(key)?;
        let at = self
            .by_base
            .partition_point(|(base, _)| *base < removed.base);
        if self.by_base.get(at).is_some_and(|(_, k)| *k == key) {
            self.by_base.remove(at);
        }
        Some(removed)
    }
}

impl Table {
    pub fn new() -> Table {
        Table {
            inner: RwLock::new(Inner {
                reservations: SlotMap::with_key(),
                by_base: Vec::new(),
                cursor: LOWEST,
            }),
        }
    }

    /// Reserves `size` bytes of address space and answers its base.
    ///
    /// `size` is rounded up to [`GRANULARITY`]. With `top_down` the range is
    /// placed as high as it fits, which is what `MEM_TOP_DOWN` asks for.
    pub fn reserve(&self, size: u64, top_down: bool) -> Result<u64, RegionError> {
        let size = round_up(size.max(PAGE), GRANULARITY).ok_or(RegionError::NotEnoughMemory)?;
        let mut inner = self.inner.write();
        let base = inner.place(size, top_down)?;
        let pages = (size / PAGE) as usize;
        inner.insert_reservation(Reservation {
            base,
            size,
            allocation_protect: PAGE_NOACCESS,
            kind: MEM_PRIVATE,
            committed: bitvec![0; pages],
            protect: std::collections::BTreeMap::new(),
        });
        tracing::debug!(base, size, top_down, "reserved");
        Ok(base)
    }

    /// Commits `size` bytes at `base` with `protect` (`VirtualAlloc`'s
    /// `MEM_COMMIT`). Committing a page twice just changes its protection, as
    /// on Windows.
    pub fn commit(&self, base: u64, size: u64, protect: u32) -> Result<(), RegionError> {
        self.for_pages(base, size, |reservation, first, last| {
            for page in first..last {
                reservation.committed.set(page, true);
                reservation.protect.insert(page, protect);
            }
            Ok(())
        })
    }

    /// Drops committed pages at once (`MEM_DECOMMIT`); a later commit reads
    /// zero.
    pub fn decommit(&self, base: u64, size: u64) -> Result<(), RegionError> {
        self.for_pages(base, size, |reservation, first, last| {
            for page in first..last {
                reservation.committed.set(page, false);
                reservation.protect.remove(&page);
            }
            Ok(())
        })
    }

    /// Sets the protection of a committed range (`VirtualProtect`).
    pub fn protect(&self, base: u64, size: u64, protect: u32) -> Result<(), RegionError> {
        self.for_pages(base, size, |reservation, first, last| {
            for page in first..last {
                if !reservation.committed[page] {
                    return Err(RegionError::InvalidAddress);
                }
                reservation.protect.insert(page, protect);
            }
            Ok(())
        })
    }

    /// Releases a whole reservation (`MEM_RELEASE`), answering its size.
    pub fn release(&self, base: u64) -> Result<u64, RegionError> {
        let mut inner = self.inner.write();
        // `release` names a reservation's own base, so the index finds it
        // directly; a scan here would make every release cost the title's
        // whole address space.
        let key = inner
            .find_key(base)
            .filter(|key| inner.reservations[*key].base == base)
            .ok_or(RegionError::InvalidAddress)?;
        let size = inner.remove_reservation(key).map_or(0, |r| r.size);
        inner.cursor = inner.cursor.min(base);
        tracing::debug!(base, size, "released");
        Ok(size)
    }

    /// The run of like pages containing `address` (`VirtualQuery`), or `None`
    /// when the table never handed that address out.
    ///
    /// One binary search over the bases and no walk of the reservations: a
    /// title that queries in a loop pays a logarithm per call, not the number
    /// of reservations it happens to have standing.
    pub fn query(&self, address: u64) -> Option<BasicInformation> {
        let inner = self.inner.read();
        let reservation = inner.find(address)?;
        let page = ((address - reservation.base) / PAGE) as usize;
        let state = if reservation.committed[page] {
            MEM_COMMIT
        } else {
            MEM_RESERVE
        };
        let protect = reservation.protect.get(&page).copied().unwrap_or(0);
        // The run is as long as this page's state and protection last.
        //
        // `protect` is a sorted map holding only pages that were committed,
        // so the next page whose protection differs is the next key above
        // this one: a lookup, not a probe per page. The scan it replaces was
        // paid per page, and a reservation that is mostly reserved is mostly
        // pages `protect` has no entry for -- the free region above a title's
        // heap cost the whole reservation to query. `committed` still ends
        // the run at the first page of the other state.
        let total = reservation.committed.len();
        let next_different_state = || {
            // Invariant: `page` matches and `hi` is past the end, so the
            // answer is in `(page, total]`. The midpoint rounds up, so a
            // range of two always makes progress.
            let (mut lo, mut hi) = (page, total);
            while hi - lo > 1 {
                let mid = lo + (hi - lo).div_ceil(2);
                if reservation.committed[mid] == reservation.committed[page] {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            hi
        };
        // The next recorded page whose protection actually differs. Every
        // committed page has an entry, so the entries in between are pages
        // with this page's own protection and the walk past them is short --
        // the alternative, comparing each page's entry, is what the old loop
        // did and this only pays for the pages that were recorded.
        let by_protect = reservation
            .protect
            .range((page + 1)..)
            .find(|&(_, &other)| other != protect)
            .map_or(total, |(&next, _)| next);
        let end = by_protect.min(next_different_state());
        Some(BasicInformation {
            base_address: reservation.base + page as u64 * PAGE,
            allocation_base: reservation.base,
            allocation_protect: reservation.allocation_protect,
            partition_id: 0,
            region_size: (end - page) as u64 * PAGE,
            state,
            protect: if state == MEM_COMMIT {
                protect
            } else {
                PAGE_NOACCESS
            },
            kind: reservation.kind,
        })
    }

    /// How many reservations stand, for a leak check at exit.
    pub fn reservations(&self) -> usize {
        self.inner.read().reservations.len()
    }

    /// Runs `f` over the pages of `base..base + size`, which must lie inside
    /// one reservation and start at a page boundary.
    fn for_pages(
        &self,
        base: u64,
        size: u64,
        f: impl FnOnce(&mut Reservation, usize, usize) -> Result<(), RegionError>,
    ) -> Result<(), RegionError> {
        if base % PAGE != 0 || size == 0 || size % PAGE != 0 {
            return Err(RegionError::InvalidParameter);
        }
        let mut inner = self.inner.write();
        // The index, not a scan of every reservation: the same reason as
        // `query`, and this is on the commit path.
        let key = inner
            .find_key(base)
            .ok_or(RegionError::InvalidAddress)?;
        let reservation = inner
            .reservations
            .get_mut(key)
            .ok_or(RegionError::InvalidAddress)?;
        let last_address = base.checked_add(size).ok_or(RegionError::InvalidParameter)?;
        if last_address > reservation.end() {
            return Err(RegionError::InvalidAddress);
        }
        let first = ((base - reservation.base) / PAGE) as usize;
        let last = first + (size / PAGE) as usize;
        f(reservation, first, last)
    }
}

impl Inner {
    /// The lowest (or highest) free, aligned range of `size` bytes.
    fn place(&mut self, size: u64, top_down: bool) -> Result<u64, RegionError> {
        // The index is already ordered by base, so the walk reads it directly
        // and copies nothing: the gap search below is a pass over it, and the
        // Vec-and-sort this used to build on every placement was the whole
        // cost of a reservation.
        let taken: &[(u64, Region)] = &self.by_base;
        let candidate = if top_down {
            let mut end = HIGHEST / GRANULARITY * GRANULARITY;
            let mut found = None;
            for &(base, key) in taken.iter().rev() {
                let len = self.reservations[key].size;
                if let Some(start) = end.checked_sub(size)
                    && start >= base + len
                {
                    found = Some(start);
                    break;
                }
                end = base.min(end);
            }
            found.or_else(|| end.checked_sub(size).filter(|&start| start >= LOWEST))
        } else {
            let mut start = self.cursor.max(LOWEST);
            // Enter the index at the first entry that could still matter,
            // not at `LOWEST`: the old walk stepped past every standing
            // reservation on every call, so a placement cost the process's
            // whole address space. An entry ending at or below the cursor
            // fits nothing and moves nothing, so skipping it is exact.
            let mut at = self
                .by_base
                .partition_point(|&(_, key)| self.reservations[key].end() <= start);
            let mut found = None;
            while let Some(&(base, key)) = self.by_base.get(at) {
                at += 1;
                let len = self.reservations[key].size;
                if start.saturating_add(size) <= base {
                    found = Some(start);
                    break;
                }
                if base + len > start {
                    start = round_up(base + len, GRANULARITY).ok_or(RegionError::NotEnoughMemory)?;
                }
            }
            match found {
                Some(start) => Some(start),
                None => start.checked_add(size).filter(|&e| e <= HIGHEST).map(|_| start),
            }
        };
        let base = candidate.ok_or(RegionError::NotEnoughMemory)?;
        if !top_down {
            self.cursor = base + size;
        }
        Ok(base)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reservation_is_granular_and_queryable() {
        let table = Table::new();
        let base = table.reserve(PAGE, false).expect("a page of address space");
        assert_eq!(base % GRANULARITY, 0, "the base is granular");
        let info = table.query(base).expect("the reservation it just made");
        assert_eq!(info.state, MEM_RESERVE);
        assert_eq!(info.protect, PAGE_NOACCESS);
        assert_eq!(info.region_size, GRANULARITY, "rounded up to the granularity");
        assert_eq!(info.allocation_base, base);
        assert_eq!(info.kind, MEM_PRIVATE);
    }

    #[test]
    fn commit_protects_and_decommit_reports_no_access_again() {
        let table = Table::new();
        let base = table.reserve(LARGE_PAGE, false).expect("2 MiB");
        table.commit(base, 2 * PAGE, PAGE_READWRITE).expect("commit");
        let info = table.query(base).expect("committed");
        assert_eq!(info.state, MEM_COMMIT);
        assert_eq!(info.protect, PAGE_READWRITE);
        assert_eq!(info.region_size, 2 * PAGE, "the run stops at the uncommitted page");

        table.protect(base, PAGE, PAGE_EXECUTE_READ).expect("protect");
        assert_eq!(table.query(base).unwrap().protect, PAGE_EXECUTE_READ);
        assert_eq!(table.query(base + PAGE).unwrap().protect, PAGE_READWRITE);

        table.decommit(base, 2 * PAGE).expect("decommit");
        assert_eq!(table.query(base + PAGE).unwrap().state, MEM_RESERVE);
    }

    #[test]
    fn protecting_an_uncommitted_page_is_refused() {
        let table = Table::new();
        let base = table.reserve(GRANULARITY, false).expect("one page");
        assert_eq!(
            table.protect(base, PAGE, PAGE_READONLY),
            Err(RegionError::InvalidAddress)
        );
        table.commit(base, GRANULARITY, PAGE_READWRITE).expect("all of it");
        assert_eq!(
            table.commit(base, GRANULARITY + PAGE, PAGE_READWRITE),
            Err(RegionError::InvalidAddress)
        );
    }

    #[test]
    fn reservations_do_not_overlap_and_release_frees_the_range() {
        let table = Table::new();
        let a = table.reserve(2 * GRANULARITY, false).expect("two pages");
        let b = table.reserve(GRANULARITY, false).expect("one page");
        assert!(b >= a + 2 * GRANULARITY, "the second does not overlap the first");
        assert_eq!(table.release(a).expect("released"), 2 * GRANULARITY);
        assert_eq!(table.reservations(), 1);
        let c = table.reserve(GRANULARITY, false).expect("the freed range is reused");
        assert_eq!(c, a, "the lowest free range is taken again");
    }

    #[test]
    fn top_down_lands_high_and_still_does_not_overlap() {
        let table = Table::new();
        let high = table.reserve(GRANULARITY, true).expect("from the top");
        assert!(high > HIGHEST / 2, "a top-down reservation is high");
        let next = table.reserve(GRANULARITY, true).expect("the next one down");
        assert!(next < high, "the second lands below the first");
        assert_eq!(high - next, GRANULARITY, "with nothing wasted between them");
    }

    #[test]
    fn an_address_the_table_never_handed_out_is_unknown() {
        let table = Table::new();
        assert!(table.query(HIGHEST - PAGE).is_none());
        let base = table.reserve(GRANULARITY, false).expect("one page");
        assert!(table.query(base + GRANULARITY).is_none(), "past the end");
    }

    #[test]
    fn a_guard_bit_is_kept_apart_from_the_access_bits() {
        let table = Table::new();
        let base = table.reserve(GRANULARITY, false).expect("one page");
        table.commit(base, GRANULARITY, PAGE_READWRITE).expect("commit");
        table
            .protect(base, GRANULARITY, PAGE_READWRITE | PAGE_GUARD)
            .expect("guard it");
        let info = table.query(base).unwrap();
        assert_eq!(info.protect & PAGE_GUARD, PAGE_GUARD);
        assert_eq!(info.protect & !PAGE_GUARD, PAGE_READWRITE);
    }

    /// Every place an address can fall relative to a reservation, because the
    /// index answers with the last base `<= address` and then checks
    /// containment: the empty table, before the first, the first byte, a page
    /// inside, the last byte, the gap a release leaves between two, and past
    /// the last.
    #[test]
    fn a_query_lands_wherever_the_address_falls() {
        let table = Table::new();
        assert!(table.query(0).is_none(), "an empty table knows nothing");
        let a = table.reserve(2 * GRANULARITY, false).expect("two pages");
        let b = table.reserve(GRANULARITY, false).expect("one page");
        let c = table.reserve(GRANULARITY, false).expect("one page");
        assert_eq!((b, c), (a + 2 * GRANULARITY, b + GRANULARITY));

        assert!(table.query(a - GRANULARITY).is_none(), "before the first");
        assert_eq!(table.query(a).unwrap().base_address, a, "the first byte");
        let inside = table.query(a + GRANULARITY + PAGE).expect("a page inside");
        assert_eq!(inside.base_address, a + GRANULARITY + PAGE, "inside");
        assert_eq!(inside.state, MEM_RESERVE, "never committed");
        let last = table.query(c + GRANULARITY - 1).expect("the last byte");
        assert_eq!(last.allocation_base, c, "the last byte is still inside");
        assert_eq!(
            last.base_address,
            c + GRANULARITY - PAGE,
            "the region starts at the last page"
        );
        assert_eq!(last.region_size, PAGE, "and the run is that one page");

        assert_eq!(table.release(b).expect("released"), GRANULARITY);
        assert!(table.query(b).is_none(), "in the gap a release left");
        assert!(table.query(c + GRANULARITY).is_none(), "after the last");
    }

    /// The gap search's policy, one case per shape of request: an empty
    /// table, a request that fits the hole a release left between two
    /// neighbours, one too wide for that hole, and one no gap fits.
    #[test]
    fn a_reservation_lands_in_the_first_gap_that_fits() {
        let table = Table::new();
        let first = table.reserve(GRANULARITY, false).expect("the first");
        assert_eq!(first, LOWEST, "an empty table starts at the bottom");
        let b = table.reserve(2 * GRANULARITY, false).expect("two pages");
        let c = table.reserve(GRANULARITY, false).expect("one page");
        assert_eq!((b, c), (first + GRANULARITY, first + 3 * GRANULARITY));
        assert_eq!((b, c), (first + GRANULARITY, b + 2 * GRANULARITY));

        // A release rewinds the cursor to the hole it leaves, so the next
        // request that fits it lands there.
        table.release(b).expect("released");
        let between = table.reserve(GRANULARITY, false).expect("one page");
        assert_eq!(between, b, "the gap between two neighbours is taken first");

        // Too wide for that gap, so past the last reservation standing.
        let wide = table.reserve(3 * GRANULARITY, false).expect("three pages");
        assert_eq!(wide, c + GRANULARITY, "too wide, so after the last");
        // And nothing smaller fits either, so it goes after everything.
        let huge = table.reserve(1024 * GRANULARITY, false).expect("a lot");
        assert_eq!(huge, wide + 3 * GRANULARITY, "no gap fits it");
        assert_eq!(table.reservations(), 5, "first, the gap refilled, c, wide, huge");
    }

    #[test]
    fn a_bad_range_is_a_parameter_error() {
        let table = Table::new();
        let base = table.reserve(GRANULARITY, false).expect("one page");
        assert_eq!(
            table.commit(base + 1, PAGE, PAGE_READWRITE),
            Err(RegionError::InvalidParameter),
        );
        assert_eq!(
            table.commit(base, 0, PAGE_READWRITE),
            Err(RegionError::InvalidParameter),
        );
    }
}
