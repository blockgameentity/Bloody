//! Allocators and lists: made, reset, closed.

use super::*;

pub(crate) extern "win64" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "win64" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    pub(super) kind: u32,
    pub(super) flags: u32,
    pub(super) nodes: u32,
    pub(super) barrier_batch: u32,
}

pub(crate) extern "win64" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
pub(super) fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    let list = boxed(kind, pipeline, false);
    crate::ab::list_reset(std::ptr::from_ref(&*list) as usize);
    object::hand_out(LIST, list, iid, &LIST_IIDS, out)
}

/// A list; with `thin` one whose calls are written down (it has no host list).
pub(crate) fn boxed(kind: u32, pipeline: This, thin: bool) -> Box<List> {
    let _ = thin;
    let mut list = Box::new(List {
        object: match (crate::device::newer(), thin) {
            (true, false) => Object::new(&NEWER_LIST_FUNCTIONS),
            (false, false) => Object::new(&LIST_FUNCTIONS),
            _ => Object::new(&LIST_FUNCTIONS),
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        vulkan: parking_lot::Mutex::new(crate::record::List::new()),
        stamp_ticket: std::sync::atomic::AtomicU64::new(stamp_defer::UNCLOSED),
        defer: std::sync::OnceLock::new(),
        has_uploads: std::sync::atomic::AtomicBool::new(false),
        has_value_wait: std::sync::atomic::AtomicBool::new(false),
        has_diag_event: std::sync::atomic::AtomicBool::new(false),
        policy_draw: std::sync::atomic::AtomicU8::new(crate::work_books::DRAW_NONE),
        submitted: std::sync::atomic::AtomicBool::new(false),
    });
    let _ = pipeline;
    // `VICTORY_FREE_HOOKS`: the counted or free method table instead.
    if let Some(table) = free_hooks::table_for(crate::device::newer()) {
        list.object.set_table(table);
    }
    list
}

pub(super) extern "win64" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
pub(super) extern "win64" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
pub(super) extern "win64" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

pub(super) extern "win64" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
pub(super) extern "win64" fn list_release(this: This) -> u32 {
    defer::drain(this, defer::DrainReason::Release);
    // SAFETY: `this` is one of our lists, alive until the release below.
    if !unsafe { &*this.cast::<List>() }.submitted.load(std::sync::atomic::Ordering::Acquire) {
        stamp_late::before_release(this);
    }
    object::release_boxed::<List>(this)
}
pub(super) extern "win64" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
/// The stamp-pool ticket a closed list stands for ([`stamp_defer::list_closed`]; unclosed: [`stamp_defer::UNCLOSED`]).
pub(crate) fn stamp_ticket_of(list: This) -> u64 {
    if list.is_null() {
        return stamp_defer::UNCLOSED;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*list.cast::<List>()).stamp_ticket.load(std::sync::atomic::Ordering::SeqCst) }
}
/// Marks `this` unclosed until its deferred `Op::Close` has executed.
pub(crate) fn mark_unclosed(this: This) {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).stamp_ticket.store(stamp_defer::UNCLOSED, std::sync::atomic::Ordering::SeqCst) };
}
/// Stores the list's close-time stamp ticket after all prior ops have run.
pub(crate) fn mark_closed(this: This) {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).stamp_ticket.store(stamp_defer::list_closed(), std::sync::atomic::Ordering::SeqCst) };
}
pub(super) extern "win64" fn close(this: This) -> HRESULT {
    victory_core::critpath::list_closed();
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_OTHER_CLOSE);
    let _called = crate::timeline::span("the title's Close");
    stamp_late::closed();
    if defer::close(this) {
        return S_OK;
    }
    // Everything the recording noted for the stamp pool has a ticket at or below this one.
    mark_closed(this);
    S_OK
}
pub(super) extern "win64" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    defer::drain(this, defer::DrainReason::Reset);
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's list Reset");
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_OTHER_RESET);
    // SAFETY: `this` is one of our lists.
    let list_ref = unsafe { &*this.cast::<List>() };
    // Thrown away: the tables it set are the title's again. A submission waited for them already.
    if !list_ref.submitted.swap(false, std::sync::atomic::Ordering::AcqRel) {
        stamp_late::settle(stamp_late::Why::Reset);
    }
    list_ref.stamp_ticket.store(stamp_defer::UNCLOSED, std::sync::atomic::Ordering::SeqCst);
    list_ref.policy_draw.store(crate::work_books::DRAW_NONE, std::sync::atomic::Ordering::Relaxed);
    if let Some(table) = free_hooks::table_for(crate::device::newer()) {
        // SAFETY: the title does not call into a list while it resets it.
        unsafe { (*this.cast::<List>().cast_mut()).object.set_table(table) };
    }
    crate::fence_serial::forget(this);
    crate::skin_order::forget(this);
    crate::ab::list_reset(this as usize);
    crate::reuse_census::reset(this as usize);
    crate::phys::vram_tiles_wait::forget_list(this as usize);
    crate::gpu_writes::uses::forget(this as usize);
    bake::forget(this);
    if list_ref.has_diag_event.swap(false, std::sync::atomic::Ordering::AcqRel) {
        value_wait_diag::forget(this);
    }
    // A wait recorded and never submitted goes with the recording.
    if list_ref.has_value_wait.swap(false, std::sync::atomic::Ordering::AcqRel)
        && VALUE_WAITS_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0
    {
        let mut waits = VALUE_WAITS.lock();
        waits.retain(|&(list, _)| list != this as usize);
        VALUE_WAITS_COUNT.store(waits.len(), std::sync::atomic::Ordering::Release);
    }
    // Every submission of the list has run (submissions are waited for).
    if list_ref.has_uploads.swap(false, std::sync::atomic::Ordering::AcqRel) {
        let mut guard = list_ref.uploads.lock();
        guard.clear();
        if guard.capacity() > 64 {
            guard.shrink_to(64);
        }
    }
    // The Vulkan recording of the calls so far goes with the reset, which is
    // what a console allocator's reuse means: the same list, a fresh
    // recording.
    // SAFETY: as above; the title neither records into the list nor submits
    // it during its reset.
    list_ref.vulkan.lock().reset();
    // And with it what the list had set: D3D12 state does not outlive a reset.
    roots::reset_list(this);
    crate::pipeline::draw_state::reset(this);
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    crate::pipeline::bound(pipeline);
    let _ = this;
    S_OK
}
