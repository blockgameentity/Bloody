use super::*;

#[test]
fn shrink_idle_trims_spiked_backlog_and_ready_when_enabled() {
    let mut m: Model<u64> = Model::new();
    for i in 0..200u64 {
        m.submit_deferred(1, QueueLane::Graphics, false, i, 1);
    }
    assert!(m.queues[&1].backlog.capacity() > BACKLOG_SHRINK_CAP);
    m.ready.reserve(200);
    assert!(m.ready.capacity() > READY_SHRINK_CAP);

    m.queues.get_mut(&1).unwrap().backlog.clear();
    m.ready.clear();

    m.set_shrink(false);
    m.shrink_idle();
    assert!(m.queues[&1].backlog.capacity() > BACKLOG_SHRINK_CAP);
    assert!(m.ready.capacity() > READY_SHRINK_CAP);

    m.set_shrink(true);
    m.shrink_idle();
    assert!(m.queues[&1].backlog.capacity() <= BACKLOG_SHRINK_CAP);
    assert!(m.ready.capacity() <= READY_SHRINK_CAP);
}

#[test]
fn shrink_fences_trims_sparse_table_after_eviction_or_forget() {
    let mut m: Model<u8> = Model::new();
    m.set_precise(true);
    m.fences.reserve(8192);
    let spiked_cap = m.fences.capacity();
    assert!(spiked_cap > FENCE_SHRINK_CAP);
    m.fences.insert(1, Fence::default());
    m.forget_fence(1);
    assert!(m.fences.capacity() < spiked_cap, "expected shrink from {spiked_cap}");
}
