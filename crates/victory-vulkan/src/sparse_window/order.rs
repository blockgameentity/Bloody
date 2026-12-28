//! Ordering of sparse binds against the title queue's submissions (the pure half, no device).
//!
//! Binds go through the module's own queue, so nothing orders them against the title's graphics
//! and compute lanes. Two cases need it:
//!
//! * a **rebind** (a live page now shows other memory) must not land while a submission issued
//!   before it can still read the old page: the bind waits (on the GPU, as semaphore waits of the
//!   `vkQueueBindSparse`) for the newest value of each lane issued so far ([`Mark`]). A bind of an
//!   unbound gap, or a repeat, needs nothing.
//! * an **unbind of a retracted chunk** (demotion: the title's view went back to host memory) is not
//!   urgent, and the retracting thread must not block: it is queued with the issued [`Mark`] and
//!   applied by [`Unbinds::take_ready`] once the lanes' completed values pass it (no wait at all).
//!
//! The device-facing hooks are [`Order`] (set once by `victory-gpu`, which owns the timelines).

/// Newest submission value issued per lane (graphics, compute): what must complete first.
pub type Mark = [u64; 2];

/// Whether every lane's completed value has reached `mark`.
pub fn reached(mark: Mark, completed: Mark) -> bool {
    mark[0] <= completed[0] && mark[1] <= completed[1]
}

/// The lane waits a bind needs: `(lane, value)` for each lane still short of `mark` whose timeline
/// semaphore exists (`semaphores[lane] != 0`).
pub fn waits(mark: Mark, completed: Mark, semaphores: [u64; 2]) -> Vec<(usize, u64)> {
    (0..2).filter(|&l| mark[l] > completed[l] && semaphores[l] != 0).map(|l| (l, mark[l])).collect()
}

/// How `victory-gpu` tells this module about the title's lanes.
#[derive(Clone, Copy)]
pub struct Order {
    /// Newest values issued so far.
    pub mark: fn() -> Mark,
    /// Values the GPU has completed.
    pub completed: fn() -> Mark,
    /// Raw `VkSemaphore` handles of the lanes' timelines (0 = no such lane).
    pub semaphores: fn() -> [u64; 2],
}

/// Unbinds waiting for the GPU to pass a mark.
#[derive(Default)]
pub struct Unbinds {
    list: Vec<(u64, Mark)>,
}

impl Unbinds {
    /// Queues the release of everything `owner` (a memory handle) holds once `mark` is reached.
    pub fn push(&mut self, owner: u64, mark: Mark) {
        match self.list.iter_mut().find(|(o, _)| *o == owner) {
            // A later retract of the same memory only extends what it waits for.
            Some((_, m)) => *m = [m[0].max(mark[0]), m[1].max(mark[1])],
            None => self.list.push((owner, mark)),
        }
    }

    /// The owners whose mark `completed` has reached, removed.
    pub fn take_ready(&mut self, completed: Mark) -> Vec<u64> {
        let (ready, wait): (Vec<_>, Vec<_>) = self.list.drain(..).partition(|&(_, m)| reached(m, completed));
        self.list = wait;
        ready.into_iter().map(|(o, _)| o).collect()
    }

    /// Takes `owner`'s pending release out of the queue, answering its mark: the memory is about to be
    /// bound again, so the old pages must go first (the caller unbinds them after that mark) or the
    /// deferred release would later unbind the new pages.
    pub fn take(&mut self, owner: u64) -> Option<Mark> {
        let i = self.list.iter().position(|(o, _)| *o == owner)?;
        Some(self.list.remove(i).1)
    }

    /// Whether a release of `owner` is pending.
    pub fn holds(&self, owner: u64) -> bool {
        self.list.iter().any(|(o, _)| *o == owner)
    }

    /// Forgets `owner` (its memory is being freed: a handle may be reused).
    pub fn forget(&mut self, owner: u64) {
        self.list.retain(|(o, _)| *o != owner);
    }

    /// Whether any deferred unbind has reached `completed`.
    pub fn has_ready(&self, completed: Mark) -> bool {
        self.list.iter().any(|&(_, m)| reached(m, completed))
    }

    /// Owners whose mark `completed` has reached, without removing them yet.
    pub fn ready_owners(&self, completed: Mark) -> Vec<u64> {
        self.list.iter().filter(|&&(_, m)| reached(m, completed)).map(|&(o, _)| o).collect()
    }

    /// Removes `owners` after their deferred unbinds have been submitted.
    pub fn remove_owners(&mut self, owners: &[u64]) {
        self.list.retain(|(o, _)| !owners.contains(o));
    }

    pub fn len(&self) -> usize {
        self.list.len()
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse_window::Books;

    /// A model of the title timeline: submissions read pages and the GPU completes them in order.
    struct Model {
        issued: Mark,
        completed: Mark,
        books: Books,
        #[allow(dead_code)]
        unbinds: Unbinds,
        /// Pages (window offsets) read by the submission with a given graphics value.
        reads: Vec<(u64, u64)>,
        /// What a read of `off` by value `v` saw when it ran, recorded by `run_to`.
        seen: Vec<(u64, u64, Option<u64>)>,
    }

    impl Model {
        fn new() -> Model {
            Model { issued: [0; 2], completed: [0; 2], books: Books::default(), unbinds: Unbinds::default(), reads: vec![], seen: vec![] }
        }
        fn submit_read(&mut self, off: u64) -> u64 {
            self.issued[0] += 1;
            self.reads.push((self.issued[0], off));
            self.issued[0]
        }
        /// The GPU completes graphics values up to `v`; each read sees the page's owner then.
        fn run_to(&mut self, v: u64) {
            for &(val, off) in self.reads.clone().iter().filter(|&&(val, _)| val > self.completed[0] && val <= v) {
                let owner = self.books.is_bound(off, 0x1_0000, 1, 0).then_some(1);
                let owner = owner.or_else(|| self.books.is_bound(off, 0x1_0000, 2, 0).then_some(2));
                self.seen.push((val, off, owner));
            }
            self.completed[0] = v;
        }
        /// A bind as the module does it: how many lane waits it must carry.
        fn bind(&mut self, off: u64, owner: u64) -> Vec<(usize, u64)> {
            let hazard = self.books.would_replace(off, 0x1_0000, owner, 0);
            let w = if hazard { waits(self.issued, self.completed, [11, 12]) } else { vec![] };
            // With the waits honoured the bind lands after the GPU passed them.
            if let Some(&(_, v)) = w.iter().find(|w| w.0 == 0) {
                self.run_to(v);
            }
            self.books.bind(off, 0x1_0000, owner, 0);
            w
        }
    }

    #[test]
    fn a_rebind_of_a_page_in_flight_waits_for_the_submissions_that_read_it() {
        let mut m = Model::new();
        assert!(m.bind(0, 1).is_empty(), "first bind of a gap: no wait");
        let v = m.submit_read(0);
        m.submit_read(0);
        let w = m.bind(0, 2);
        assert_eq!(w, vec![(0, 2)], "waits for the newest issued graphics value");
        // Both in-flight reads saw the old page; none saw the new one.
        assert!(m.seen.iter().all(|&(val, _, o)| val <= 2 && o == Some(1)), "{:?} (first read {v})", m.seen);
        assert_eq!(m.seen.len(), 2);
    }

    #[test]
    fn a_rebind_after_the_gpu_passed_everything_or_a_repeat_waits_for_nothing() {
        let mut m = Model::new();
        m.bind(0, 1);
        m.submit_read(0);
        m.run_to(1);
        assert!(m.bind(0, 2).is_empty(), "nothing in flight");
        m.submit_read(0);
        assert!(m.bind(0, 2).is_empty(), "a repeat is no hazard");
    }

    #[test]
    fn a_lane_without_a_timeline_is_not_waited_for() {
        assert_eq!(waits([3, 4], [0, 0], [11, 0]), vec![(0, 3)]);
        assert_eq!(waits([3, 4], [3, 1], [11, 12]), vec![(1, 4)]);
        assert!(waits([0, 0], [0, 0], [11, 12]).is_empty());
    }

    #[test]
    fn a_retract_unbinds_only_once_the_gpu_is_past_the_mark() {
        let mut u = Unbinds::default();
        u.push(7, [5, 0]);
        u.push(8, [9, 2]);
        u.push(7, [6, 1]);
        assert_eq!(u.len(), 2, "same owner merges");
        assert!(u.take_ready([5, 5]).is_empty(), "the later mark of owner 7 (6) is not reached");
        assert_eq!(u.take_ready([6, 1]), vec![7]);
        assert_eq!(u.take_ready([9, 1]), Vec::<u64>::new());
        assert_eq!(u.take_ready([9, 2]), vec![8]);
        assert!(u.is_empty());
    }

    #[test]
    fn a_rebound_owner_takes_its_pending_release_out_so_it_cannot_unbind_the_new_pages() {
        let mut u = Unbinds::default();
        u.push(7, [5, 2]);
        assert_eq!(u.take(7), Some([5, 2]));
        assert_eq!(u.take(7), None);
        assert!(u.take_ready([99, 99]).is_empty(), "nothing left to unbind later");
    }

    #[test]
    fn a_freed_memorys_handle_is_forgotten() {
        let mut u = Unbinds::default();
        u.push(7, [5, 0]);
        u.forget(7);
        assert!(u.take_ready([99, 99]).is_empty(), "a reused handle must not be unbound by the old retract");
    }
}
