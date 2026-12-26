//! `ExecuteCommandLists` in the free window: the lists' value waits, label writes and root-parameter
//! slices go on as ever, their commands do not.

use victory_vulkan::stream::Stream;

use crate::object::This;

/// One empty stream per list, so the lanes and the segment planner (`crate::value_hold`) see the
/// submission the title made. No root block is published and no bind injected: there is no command that
/// would read them.
pub(crate) fn submit(queue_id: usize, queue_kind: u32, lists: &[This], enter_us: Option<u64>, between_us: u64) {
    let Some(shared) = crate::record::shared() else {
        return;
    };
    crate::list::finish_deferred(lists);
    crate::list::stamp_late::join();
    // Deferred table stamps of lists recorded before the window are waited for as ever: once the fence
    // moves the title may reuse a table a stamp worker would still write into.
    let stamps = crate::list::stamp_defer::needed(lists.iter().map(|&l| crate::list::stamp_ticket_of(l)));
    crate::list::stamp_defer::join_upto(stamps);
    let streams: Vec<Stream> = lists.iter().map(|_| Stream::new()).collect();
    let lane = crate::record::submit2::select_lane(queue_kind, shared.has_async_compute(), &streams);
    let (value_wait, holds) = crate::list::take_value_waits(queue_id, lists);
    // Lists recorded before the window wrote slices: the ring keeps them until this has run.
    let slices = crate::list::roots::carry::of(lists);
    if crate::list::value_wait_hold() {
        let s = crate::value_hold::Submission { queue: queue_id, queue_kind, lane, value_wait, lists, streams, holds, slices, enter_us, between_us };
        crate::value_hold::submit(shared, s);
        return;
    }
    let pending = crate::queue_issue::Pending {
        streams,
        queue_kind,
        lists: lists.len(),
        slices, tables: None, heap_writes: Default::default(),
        enter_us,
        between_us,
        planned_us: enter_us.map_or(0, |_| crate::queue_timeline::unix_us()),
        writes: Vec::new(),
        skin: lists.iter().flat_map(|&l| crate::skin_order::take(l)).collect(),
        tile_writes: crate::phys::vram_tiles_wait::of_lists(lists.iter().map(|&l| l as usize)),
        stamp_ticket: 0,
        ahead: None,
        called: crate::ab::frames::called(),
    };
    if let Some(ticket) = shared.xq().submit_pending(queue_id, lane, value_wait, pending) {
        crate::queue_issue::issue(shared, ticket);
    }
}
