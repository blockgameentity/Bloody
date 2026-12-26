//! The device word of a root argument that has not changed since this thread's last publish (`VICTORY_ROOT_WORD_REUSE=1`, off).
//!
//! A flush resolves every active root slot, though most often one of them changed. The word is a pure function of the
//! address (after `content_of`) and three tables, so it is kept by `(root slot, address)` and holds while no table changed:
//!
//! | what moves an address | seen by |
//! |---|---|
//! | a mirrored heap made or dropped | `MIRRORS_GEN` (odd while being written) |
//! | an import made, moved, retired; a VRAM shadow or chunk window published or taken away | `IMPORTS.generation()` |
//! | a tile promoted, demoted, remapped | `vram_tiles::generation()` (odd while being published) |
//! | another render target or depth record at the argument | nothing: `content_of` runs for every slot, every time |
//! | a page excluded from imports | nothing: `excluded_va` is asked for every slot, and an excluded one is resolved whole |
//! | an address nothing maps yet (its word is the address) | nothing: never kept, each resolve asks for the import again |
//! | the heap word, sampler heap word, inline constants | not kept here: `words::finish` and `sampler_heap::add` write them |
//!
//! It is per thread and not per list: the word does not depend on the list, so a `Reset` or a recycled list has nothing to
//! forget. Two addresses a slot, so a list's graphics and compute arguments, resolved in turn, do not push each other out.

use std::cell::{Cell, OnceCell};
use std::sync::LazyLock;

use crate::sharded::Sharded;

const SLOTS: usize = 64;
/// Beside a device address: it lies in the tile window.
const TILE: u64 = 1 << 63;
/// Slots counted in the thread before the shared counters are touched.
const COUNT_EVERY: u32 = 1024;

static REUSED: Sharded = Sharded::new();
static RANGED: Sharded = Sharded::new();
static RESOLVED: Sharded = Sharded::new();

/// How a slot's word was found.
#[derive(Clone, Copy)]
pub(super) enum Found {
    /// Kept from an earlier publish.
    Reused,
    /// From one of the thread's import ranges (`ROOT_LAST`).
    Ranged,
    /// From the tables, under their locks.
    Resolved,
}

/// The tables' generations a word was found under, and how tiles were in use.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Tag {
    pub mirrors: u64,
    pub imports: u64,
    pub tiles: u64,
    pub tiles_on: bool,
    pub tiles_ro: bool,
}

impl Tag {
    /// No table that says so is being written.
    #[inline]
    fn settled(self) -> bool {
        (self.mirrors | self.tiles) & 1 == 0
    }
}

#[derive(Clone, Copy)]
struct Entry {
    /// [`Memo::epoch`] it was kept in; 0 = empty.
    epoch: u64,
    address: u64,
    device: u64,
}

pub(super) struct Memo {
    tag: Cell<Tag>,
    /// Stepped whenever the tag changes: every older entry is void.
    epoch: Cell<u64>,
    open: Cell<bool>,
    slots: [[Cell<Entry>; 2]; SLOTS],
    counts: [Cell<u32>; 3],
}

impl Memo {
    fn new() -> Self {
        Self {
            tag: Cell::new(Tag { mirrors: 0, imports: 0, tiles: 0, tiles_on: false, tiles_ro: false }),
            epoch: Cell::new(1),
            open: Cell::new(false),
            slots: [const { [const { Cell::new(Entry { epoch: 0, address: 0, device: 0 }) }; 2] }; SLOTS],
            counts: [const { Cell::new(0) }; 3],
        }
    }

    /// The generations as read just now, before anything is looked up under them.
    #[inline]
    pub(super) fn settle(&self, tag: Tag) {
        if self.tag.get() != tag {
            self.tag.set(tag);
            self.epoch.set(self.epoch.get() + 1);
        }
        self.open.set(tag.settled());
    }

    /// `(in the tile window, device address)` of `address`, last seen at root `slot`.
    #[inline]
    pub(super) fn find(&self, slot: u32, address: u64) -> Option<(bool, u64)> {
        let ways = self.slots.get(slot as usize).filter(|_| self.open.get())?;
        let epoch = self.epoch.get();
        ways.iter()
            .map(Cell::get)
            .find(|e| e.epoch == epoch && e.address == address)
            .map(|e| (e.device & TILE != 0, e.device & !TILE))
    }

    /// Keeps a word found under the tag of the last [`Self::settle`].
    #[inline]
    pub(super) fn keep(&self, slot: u32, address: u64, tile: bool, device: u64) {
        // The address itself: nothing maps it yet, and the next resolve must ask for the import again.
        if device == address || device & TILE != 0 || !self.open.get() {
            return;
        }
        let Some(ways) = self.slots.get(slot as usize) else { return };
        ways[1].set(ways[0].get());
        ways[0].set(Entry { epoch: self.epoch.get(), address, device: device | if tile { TILE } else { 0 } });
    }

    #[inline]
    pub(super) fn count(&self, found: Found) {
        let c = &self.counts[found as usize];
        c.set(c.get() + 1);
        if c.get() >= COUNT_EVERY {
            [&REUSED, &RANGED, &RESOLVED][found as usize].add(u64::from(c.replace(0)));
        }
    }
}

thread_local! {
    static MINE: OnceCell<Box<Memo>> = const { OnceCell::new() };
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST: Cell<Option<bool>> = const { Cell::new(None) };
    /// Tests: words this thread reused.
    pub(crate) static TEST_REUSED: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST.with(Cell::get) {
        return on;
    }
    if let Some(on) = victory_core::ab::live::get(victory_core::ab::live::Live::RootWordReuse) {
        return on;
    }
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_ROOT_WORD_REUSE").is_some_and(|v| v == "1"));
    *ON
}

/// `f` with this thread's memo, `None` when the switch is off.
#[inline]
pub(super) fn with<R>(f: impl FnOnce(Option<&Memo>) -> R) -> R {
    if !enabled() {
        return f(None);
    }
    MINE.with(|m| {
        let memo: &Memo = m.get_or_init(|| {
            crate::counters::register_provider(fields);
            Box::new(Memo::new())
        });
        f(Some(memo))
    })
}

/// `roots.words_{reused,ranged,resolved}`, each exact to within 1,023 a thread.
fn fields(out: &mut Vec<(String, u64)>) {
    for (name, c) in [("reused", &REUSED), ("ranged", &RANGED), ("resolved", &RESOLVED)] {
        out.push((format!("roots.words_{name}"), c.get()));
    }
}

#[cfg(test)]
#[path = "root_memo_tests.rs"]
mod tests;
