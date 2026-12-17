//! Bookkeeping for the batched detile path's per-thread resources. Device-free.
//!
//! [`Gens`]: descriptor pools of one thread, used as generations. A set is never
//! freed alone; a pool is reset once every set taken from it belongs to work
//! the timeline has passed (`vkResetDescriptorPool`: no per-set free, no global
//! pool limit that makes every worker wait for the GPU).
//! [`Graveyard`]: what a thread leaves behind when it exits while its work is
//! still in flight, freed by whoever sees the timeline pass its value.

/// One pool and what is known about its sets.
#[derive(Debug)]
struct Gen<P> {
    pool: P,
    /// Sets taken since the last reset.
    used: u32,
    /// Of `used`, those whose submission has no value yet.
    pending: u32,
    /// Highest value of a submission that used this pool.
    last: u64,
}

/// What [`Gens::alloc`] decided.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Alloc {
    /// Take the sets from pool generation `idx`; reset these generations
    /// first (their pools).
    Use { idx: usize, resets: Vec<usize> },
    /// Make a pool with room for `cap` sets, [`Gens::add`] it, ask again.
    /// (`resets` as above: do them before asking again.)
    NeedPool { resets: Vec<usize> },
    /// Every pool is busy: wait for the timeline to reach this value, ask again.
    Wait(u64),
    /// The request can never fit one pool.
    TooBig,
}

pub(super) struct Gens<P> {
    gens: Vec<Gen<P>>,
    cur: usize,
    cap: u32,
    max_pools: usize,
}

impl<P: Copy> Gens<P> {
    pub(super) fn new(cap: u32, max_pools: usize) -> Self {
        Gens {
            gens: Vec::new(),
            cur: 0,
            cap,
            max_pools,
        }
    }

    pub(super) fn cap(&self) -> u32 {
        self.cap
    }

    pub(super) fn pool(&self, idx: usize) -> P {
        self.gens[idx].pool
    }

    pub(super) fn pools(&self) -> impl Iterator<Item = P> + '_ {
        self.gens.iter().map(|g| g.pool)
    }

    /// Highest value any pool is still waiting for (what an exiting thread
    /// leaves in the graveyard under).
    pub(super) fn last_value(&self) -> u64 {
        self.gens.iter().map(|g| g.last).max().unwrap_or(0)
    }

    pub(super) fn add(&mut self, pool: P) {
        self.gens.push(Gen {
            pool,
            used: 0,
            pending: 0,
            last: 0,
        });
    }

    /// Plans taking `n` sets given the timeline's completed value `done`.
    /// Counts the sets as taken (and pending) when the answer is `Use`.
    pub(super) fn alloc(&mut self, n: u32, done: u64) -> Alloc {
        if n > self.cap {
            return Alloc::TooBig;
        }
        let mut resets = Vec::new();
        for (i, g) in self.gens.iter_mut().enumerate() {
            if g.used > 0 && g.pending == 0 && g.last <= done {
                g.used = 0;
                g.last = 0;
                resets.push(i);
            }
        }
        let cap = self.cap;
        let fits = |g: &Gen<P>| cap - g.used >= n;
        let pick = if self.gens.get(self.cur).is_some_and(fits) {
            Some(self.cur)
        } else {
            self.gens.iter().position(fits)
        };
        if let Some(idx) = pick {
            self.cur = idx;
            let g = &mut self.gens[idx];
            g.used += n;
            g.pending += n;
            return Alloc::Use { idx, resets };
        }
        if self.gens.len() < self.max_pools {
            return Alloc::NeedPool { resets };
        }
        // Wait for the pool that frees first; a pool with pending sets frees
        // when its submission gets a value, which only its own thread does.
        match self
            .gens
            .iter()
            .filter(|g| g.pending == 0)
            .map(|g| g.last)
            .min()
        {
            Some(v) => Alloc::Wait(v),
            None => Alloc::TooBig,
        }
    }

    /// The `n` sets taken from `idx` went out in the submission signalling `value`.
    pub(super) fn stamp(&mut self, idx: usize, n: u32, value: u64) {
        let g = &mut self.gens[idx];
        g.pending = g.pending.saturating_sub(n);
        g.last = g.last.max(value);
    }

    /// The `n` sets taken from `idx` were never submitted (they stay used
    /// until the pool's next reset; nothing waits on them).
    pub(super) fn abort(&mut self, idx: usize, n: u32) {
        let g = &mut self.gens[idx];
        g.pending = g.pending.saturating_sub(n);
    }
}

/// Things to free once the timeline passes their value.
pub(super) struct Graveyard<T> {
    items: Vec<(u64, T)>,
}

impl<T> Graveyard<T> {
    pub(super) const fn new() -> Self {
        Graveyard { items: Vec::new() }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub(super) fn bury(&mut self, value: u64, t: T) {
        self.items.push((value, t));
    }

    /// Removes and returns what the timeline (`done`) has passed.
    #[allow(dead_code)]
    pub(super) fn reap(&mut self, done: u64) -> Vec<T> {
        self.reap_if(|v, _| v <= done)
    }

    /// Removes and returns items satisfying `ready(value, &item)`.
    pub(super) fn reap_if(&mut self, mut ready: impl FnMut(u64, &T) -> bool) -> Vec<T> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < self.items.len() {
            if ready(self.items[i].0, &self.items[i].1) {
                out.push(self.items.swap_remove(i).1);
            } else {
                i += 1;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pool_is_reset_only_after_its_last_value_and_never_while_pending() {
        let mut g: Gens<u32> = Gens::new(10, 1);
        assert_eq!(g.alloc(4, 0), Alloc::NeedPool { resets: vec![] });
        g.add(100);
        assert_eq!(g.alloc(4, 0), Alloc::Use { idx: 0, resets: vec![] });
        // 6 left, 7 does not fit, the only pool is pending: nothing to wait on.
        assert_eq!(g.alloc(7, 99), Alloc::TooBig);
        g.stamp(0, 4, 5);
        assert_eq!(g.alloc(7, 4), Alloc::Wait(5));
        assert_eq!(g.alloc(7, 5), Alloc::Use { idx: 0, resets: vec![0] });
        assert_eq!(g.pool(0), 100);
    }

    #[test]
    fn a_second_pool_is_used_before_waiting() {
        let mut g: Gens<u32> = Gens::new(8, 2);
        g.add(1);
        assert!(matches!(g.alloc(8, 0), Alloc::Use { idx: 0, .. }));
        g.stamp(0, 8, 3);
        assert_eq!(g.alloc(2, 0), Alloc::NeedPool { resets: vec![] });
        g.add(2);
        assert_eq!(g.alloc(2, 0), Alloc::Use { idx: 1, resets: vec![] });
        g.stamp(1, 2, 4);
        assert_eq!(g.alloc(8, 0), Alloc::Wait(3));
        assert_eq!(g.last_value(), 4);
        assert_eq!(g.pools().collect::<Vec<_>>(), vec![1, 2]);
    }

    #[test]
    fn an_aborted_take_does_not_block_the_reset() {
        let mut g: Gens<u32> = Gens::new(4, 1);
        g.add(1);
        assert!(matches!(g.alloc(4, 0), Alloc::Use { .. }));
        g.abort(0, 4);
        // Never submitted: last == 0, so it resets at once.
        assert_eq!(g.alloc(4, 0), Alloc::Use { idx: 0, resets: vec![0] });
    }

    #[test]
    fn more_sets_than_a_pool_holds_is_refused() {
        let mut g: Gens<u32> = Gens::new(4, 2);
        assert_eq!(g.alloc(5, 0), Alloc::TooBig);
        assert_eq!(g.cap(), 4);
    }

    #[test]
    fn graveyard_frees_by_the_timeline_value() {
        let mut y = Graveyard::new();
        y.bury(5, "a");
        y.bury(9, "b");
        y.bury(2, "c");
        assert!(y.reap(1).is_empty());
        let mut r = y.reap(5);
        r.sort_unstable();
        assert_eq!(r, vec!["a", "c"]);
        assert!(!y.is_empty());
        assert_eq!(y.reap(10), vec!["b"]);
        assert!(y.is_empty());
    }
}
