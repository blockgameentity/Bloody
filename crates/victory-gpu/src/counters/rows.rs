//! Which histogram row a thread writes. A row has a thread name and, while a
//! live thread holds it, one writer: that thread records with plain loads and
//! stores instead of locked read-modify-writes. A second live thread of the
//! same name gets a row of its own (the dump merges rows by name); a row is
//! handed on to a later thread of its name when its holder ends. Threads past
//! the table share the last row and record atomically.

use std::cell::Cell;

use parking_lot::Mutex;

/// Rows kept; the last one is shared by every thread past the others and is
/// dumped as [`super::OVERFLOW_NAME`]. (64 was too few: a world load names ~53
/// guest threads plus tex-make, heap-scan and pipeline workers.)
pub(super) const THREADS: usize = 128;
const SHARED_ROW: usize = THREADS - 1;

/// Set in [`SLOT`] when this thread is the row's only writer.
const OWNED: u16 = 0x8000;
const UNSET: u16 = u16::MAX;

struct Row {
    name: String,
    taken: bool,
}

static ROWS: Mutex<Vec<Row>> = Mutex::new(Vec::new());

/// Gives the row back when the thread ends.
struct Release(Cell<usize>);

impl Drop for Release {
    fn drop(&mut self) {
        // A timer dropped by a later destructor records into the shared row.
        SLOT.with(|c| c.set(SHARED_ROW as u16));
        if let Some(row) = ROWS.lock().get_mut(self.0.get()) {
            row.taken = false;
        }
    }
}

thread_local! {
    static SLOT: Cell<u16> = const { Cell::new(UNSET) };
    static RELEASE: Release = const { Release(Cell::new(usize::MAX)) };
}

/// This thread's row, and whether it alone writes it (first use takes a lock).
#[inline]
pub(super) fn claimed() -> (usize, bool) {
    let mut s = SLOT.with(Cell::get);
    if s == UNSET {
        s = claim();
    }
    ((s & !OWNED) as usize, s & OWNED != 0)
}

pub(super) fn slot() -> usize {
    claimed().0
}

#[cold]
fn claim() -> u16 {
    let current = std::thread::current();
    let name = current.name().unwrap_or("unnamed");
    let mut rows = ROWS.lock();
    let free = rows.iter().position(|r| !r.taken && r.name == name);
    let at = free.or_else(|| {
        (rows.len() < SHARED_ROW).then(|| {
            rows.push(Row { name: name.to_owned(), taken: false });
            rows.len() - 1
        })
    });
    // Without the destructor (thread teardown) the row could never be given back.
    let s = match at {
        Some(at) if RELEASE.try_with(|r| r.0.set(at)).is_ok() => {
            rows[at].taken = true;
            at as u16 | OWNED
        }
        _ => SHARED_ROW as u16,
    };
    SLOT.with(|c| c.set(s));
    s
}

/// The named rows as `(name, row indices)`, in the order names first appeared.
pub(super) fn by_name() -> Vec<(String, Vec<usize>)> {
    let rows = ROWS.lock();
    let mut out: Vec<(String, Vec<usize>)> = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        match out.iter_mut().find(|(n, _)| *n == row.name) {
            Some((_, at)) => at.push(i),
            None => out.push((row.name.clone(), vec![i])),
        }
    }
    out
}
