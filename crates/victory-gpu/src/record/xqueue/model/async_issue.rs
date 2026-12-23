//! `VICTORY_SUBMIT_ASYNC`: submissions that always go through a queue's backlog, in order with
//! the callbacks (a present, a held write) the title's thread leaves behind, so the title's call
//! returns at once instead of standing in our slot wait until the GPU is nearly done.
//!
//! A queue held behind a `Wait` already works this way: its calls go into the backlog and the
//! release worker issues them in order once the hold ends. Here the same path is taken with no
//! hold. Per queue the order is the title's call order; between queues it is the order the queues
//! became ready (a queue's later items run after the other ready queues had a turn), which the
//! title never relied on without a fence (fences are what [`Model`] orders by).
//!
//! What a title thread that runs ahead of the issue must not be allowed to do is lap the
//! root-parameter ring: a slice is only safe to rewrite once the submission carrying it has been
//! issued and has finished (`victory_vulkan::slice_carry`), and a submission in the backlog has
//! neither. [`Model::over_cap`] is the admission rule (a count of unissued submissions and a sum of
//! their slice weights); `Live` makes the caller wait on it.

use super::{Item, Model, Point, QueueId, QueueLane};

/// A closure run by the release worker in queue order, with where the queue stands then.
pub struct Callback(Option<Box<dyn FnOnce(Point) + Send>>);

impl Callback {
    pub fn new(f: impl FnOnce(Point) + Send + 'static) -> Self {
        Callback(Some(Box::new(f)))
    }

    /// Runs it (once).
    pub fn call(mut self, point: Point) {
        if let Some(f) = self.0.take() {
            f(point);
        }
    }
}

impl std::fmt::Debug for Callback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Callback")
    }
}

impl<P> Model<P> {
    /// [`Model::submit`] that never issues at the call: the submission is queued behind whatever the
    /// queue has (nothing, then) and handed out by [`Model::next`]. `weight` is what it adds to
    /// [`Model::unissued`] until it is issued.
    pub fn submit_deferred(&mut self, queue: QueueId, lane: QueueLane, value_wait: bool, payload: P, weight: u64) {
        self.next_epoch += 1;
        let epoch = self.next_epoch;
        self.outstanding.insert(epoch, Some(weight));
        self.unissued.0 += 1;
        self.unissued.1 += weight;
        self.queues.entry(queue).or_default().backlog.push_back(Item::Submit { lane, value_wait, payload, epoch });
        self.stats.held_items += 1;
        self.requeue(queue);
    }

    /// `(submissions, summed weight)` deferred and not issued yet.
    pub fn unissued(&self) -> (u64, u64) {
        self.unissued
    }

    /// Whether a submission of `weight` must wait for the backlog to shrink: more than `max_subs`
    /// unissued, or more than `max_weight` of slices with it. An empty backlog admits anything.
    pub fn over_cap(&self, weight: u64, max_subs: u64, max_weight: u64) -> bool {
        let (n, w) = self.unissued;
        n > 0 && (n >= max_subs || w.saturating_add(weight) > max_weight)
    }

    /// One ticket and epoch, but every appended submission still owns its slices.
    /// Unweighted synchronous backlogs stay unweighted.
    pub(in crate::record::xqueue) fn charge_merge(&mut self, epoch: u64, weight: u64) {
        if let Some(Some(total)) = self.outstanding.get_mut(&epoch) {
            *total += weight;
            self.unissued.1 += weight;
        }
    }

    pub(super) fn settle_epoch(&mut self, epoch: u64) {
        if let Some(Some(w)) = self.outstanding.remove(&epoch) {
            self.unissued.0 = self.unissued.0.saturating_sub(1);
            self.unissued.1 = self.unissued.1.saturating_sub(w);
        }
    }

    /// Runs `callback` in order with `queue`'s submissions: `Some(callback)` back when the queue has
    /// nothing in front of it (the caller runs it now with [`Model::pos`]), `None` when it was queued.
    pub fn run_after(&mut self, queue: QueueId, callback: Callback) -> Option<Callback> {
        let q = self.queues.entry(queue).or_default();
        if !q.busy() {
            return Some(callback);
        }
        q.backlog.push_back(Item::Run(callback));
        self.stats.held_items += 1;
        None
    }

}

#[cfg(test)]
mod tests {
    use super::super::{Model, Next};
    use super::{Callback, QueueLane::Graphics};
    use parking_lot::Mutex;
    use std::sync::Arc;

    #[test]
    fn a_deferred_submission_is_issued_by_next_not_at_the_call() {
        let mut m = Model::new();
        m.submit_deferred(1, Graphics, false, "a", 3);
        m.submit_deferred(1, Graphics, false, "b", 2);
        assert_eq!(m.unissued(), (2, 5));
        // Per queue in call order, and the next waits for the first to be issued.
        let Some(Next::Issue(t)) = m.next() else { panic!("first") };
        assert_eq!(t.payload, "a");
        assert!(m.next().is_none(), "the queue is issuing");
        m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));
        assert_eq!(m.unissued(), (1, 2));
        let Some(Next::Issue(t)) = m.next() else { panic!("second") };
        assert_eq!(t.payload, "b");
        m.issued(t.queue, t.lane, t.epoch, t.waits, Some(2));
        assert_eq!(m.unissued(), (0, 0));
    }

    #[test]
    fn the_cap_admits_into_an_empty_backlog_and_bounds_count_and_weight() {
        let mut m: Model<u8> = Model::new();
        assert!(!m.over_cap(1_000_000, 4, 100), "an empty backlog admits a giant submission");
        m.submit_deferred(1, Graphics, false, 0, 60);
        assert!(!m.over_cap(40, 4, 100));
        assert!(m.over_cap(41, 4, 100), "weight");
        for i in 0..3 {
            m.submit_deferred(2, Graphics, false, i, 0);
        }
        assert!(m.over_cap(0, 4, 100), "count");
    }

    #[test]
    fn a_forgotten_queue_gives_its_weight_back() {
        let mut m = Model::new();
        m.submit_deferred(1, Graphics, false, 0u8, 7);
        m.submit_deferred(2, Graphics, false, 1u8, 5);
        assert_eq!(m.forget_queue(1), 1);
        assert_eq!(m.unissued(), (1, 5));
    }

    /// A present that rides the queue runs after every earlier submission was issued, and while it runs
    /// the queue is not busy: the lane sync it calls (`Live::present`, which waits for `busy` to end)
    /// must not wait for the very callback it is in.
    #[test]
    fn a_present_callback_runs_behind_the_frame_and_does_not_wait_for_itself() {
        let mut m = Model::new();
        m.submit_deferred(1, Graphics, false, 0u8, 1);
        m.submit_deferred(1, Graphics, false, 1u8, 1);
        assert!(m.busy(1));
        assert!(m.run_after(1, Callback::new(|_| {})).is_none(), "queued behind the frame's submissions");
        // A later frame's first submission lands behind the present, never ahead of it.
        m.submit_deferred(1, Graphics, false, 2u8, 1);
        let Some(Next::Issue(a)) = m.next() else { panic!("first") };
        m.issued(a.queue, a.lane, a.epoch, a.waits, Some(1));
        let Some(Next::Issue(b)) = m.next() else { panic!("second") };
        m.issued(b.queue, b.lane, b.epoch, b.waits, Some(2));
        let Some(Next::Run(c, point)) = m.next() else { panic!("the present runs before the next frame's work") };
        assert_eq!(point, [2, 0]);
        assert!(m.busy(1), "the next frame's submission is still queued behind it");
        c.call(point);
        let Some(Next::Issue(d)) = m.next() else { panic!("third") };
        assert_eq!(d.payload, 2);
        m.issued(d.queue, d.lane, d.epoch, d.waits, Some(3));
        assert!(!m.busy(1));
    }

    /// With nothing queued the present is handed back to run at the call (an idle title costs nothing).
    #[test]
    fn a_present_on_an_idle_queue_runs_at_the_call() {
        let mut m: Model<u8> = Model::new();
        assert!(m.run_after(1, Callback::new(|_| {})).is_some());
    }

    #[test]
    fn a_callback_runs_in_order_with_the_queue_and_sees_where_it_stands() {
        let mut m = Model::new();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let cb = |tag: &'static str, seen: &Arc<Mutex<Vec<(&'static str, [u64; 2])>>>| {
            let seen = Arc::clone(seen);
            Callback::new(move |p| seen.lock().push((tag, p)))
        };
        // Idle queue: handed back to run now.
        let back = m.run_after(1, cb("now", &seen)).expect("idle");
        back.call(m.pos(1));
        m.submit_deferred(1, Graphics, false, 0u8, 1);
        assert!(m.run_after(1, cb("after", &seen)).is_none());
        let Some(Next::Issue(t)) = m.next() else { panic!("issue") };
        assert!(matches!(m.next(), None), "behind the issuing submission");
        m.issued(t.queue, t.lane, t.epoch, t.waits, Some(4));
        let Some(Next::Run(c, point)) = m.next() else { panic!("run") };
        c.call(point);
        assert_eq!(*seen.lock(), vec![("now", [0, 0]), ("after", [4, 0])]);
    }
}
