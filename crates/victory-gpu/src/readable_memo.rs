//! How far a dispatch's root tables are readable, asked once for tables that lie in one stretch (`VICTORY_CH_END_MEMO`, default on, `=0` =
//! every table asks).
//!
//! `resource::readable_end` is "the first boundary past this address": the end of the arena, a hole, a trapped shadow page, a protected tile. So
//! when it says `end` for `a`, there is no boundary in `a..end` and it says `end` for every address of that stretch, as long as none
//! of the four tables changes. A dispatch asks it for each of its root tables, which the title takes from the same few arenas; live an answer is
//! two span look-ups and two snapshots of protected pages. A thread keeps its last few stretches here under the generations of all four.
//!
//! No answer is kept while a table is being published, when the `/proc/self/maps` path answers (no generation), with the old VRAM pool's
//! pages live, or when the tile snapshot does not agree (a page's trap is armed a moment before or after its publish).

use std::cell::Cell;

const WAYS: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct State {
    maps: u64,
    holes: u64,
    shadows: u64,
    tiles: u64,
}

impl State {
    /// `None`: something is changing, or nothing says when it does.
    #[inline]
    fn now() -> Option<Self> {
        let (maps, holes) = crate::maps::readable_gens()?;
        let shadows = crate::phys::vram_shadow::pub_seq();
        let tiles = crate::phys::vram_tiles::generation();
        let still = crate::phys::vram_shadow::pub_done_seq() == shadows && tiles & 1 == 0 && crate::phys::vram::capped_by_tables();
        still.then_some(Self { maps, holes, shadows, tiles })
    }
}

#[derive(Clone, Copy)]
struct Memo {
    state: State,
    /// SoA `(first address asked, end)` for zero-copy AVX2 Blood lookup; an empty way holds `0..0`.
    starts: [u64; WAYS],
    ends: [u64; WAYS],
    next: usize,
}

impl Memo {
    const EMPTY: Memo = Memo {
        state: State { maps: 0, holes: 0, shadows: 0, tiles: 1 },
        starts: [0; WAYS],
        ends: [0; WAYS],
        next: 0,
    };

    #[inline]
    fn get(&self, state: State, address: u64) -> Option<u64> {
        if self.state != state {
            return None;
        }
        if victory_blood::taint_fast::enabled() {
            return victory_blood::taint_fast::readable_memo_get(&self.starts, &self.ends, address);
        }
        (0..WAYS)
            .find(|&i| self.starts[i] <= address && address < self.ends[i])
            .map(|i| self.ends[i])
    }

    fn put(&mut self, state: State, address: u64, end: u64) {
        if self.state != state {
            *self = Self { state, ..Self::EMPTY };
        }
        // The same boundary asked from further down: one longer stretch.
        if let Some(i) = (0..WAYS).find(|&i| self.ends[i] == end) {
            self.starts[i] = self.starts[i].min(address);
            return;
        }
        let slot = self.next % WAYS;
        self.starts[slot] = address;
        self.ends[slot] = end;
        self.next = self.next.wrapping_add(1);
    }
}

thread_local! {
    static MEMO: Cell<Memo> = const { Cell::new(Memo::EMPTY) };
}

/// `resource::readable_end(address)`.
#[inline]
pub(crate) fn end(address: u64) -> Option<u64> {
    if !crate::compute_hooks::END_MEMO.on() {
        return crate::resource::readable_end(address);
    }
    let Some(state) = State::now() else { return crate::resource::readable_end(address) };
    // SAFETY of the borrow: `Cell::as_ptr` read on this thread only, no call in between.
    if let Some(end) = MEMO.with(|m| unsafe { &*m.as_ptr() }.get(state, address)) {
        return Some(end);
    }
    let end = crate::resource::readable_end(address)?;
    if end > address && State::now() == Some(state) && crate::phys::vram_tiles::published_end(address, end) == end {
        MEMO.with(|m| {
            let mut memo = m.get();
            memo.put(state, address, end);
            m.set(memo);
        });
    }
    Some(end)
}

#[cfg(test)]
#[path = "readable_memo_tests.rs"]
mod tests;
