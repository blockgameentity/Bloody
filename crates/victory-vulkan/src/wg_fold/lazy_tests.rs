//! `VICTORY_WG_FOLD_LAZY`: pending siblings in the [`Registry`], without a device.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use ash::vk::{self, Handle};
use parking_lot::Mutex;

use super::lazy_from;
use super::registry::Registry;

const BASE: u64 = 0x100;
const FOLDED: u64 = 0x200;
const FOLDED2: u64 = 0x300;

fn pipe(raw: u64) -> vk::Pipeline {
    vk::Pipeline::from_raw(raw)
}

#[test]
fn lazy_switch_defaults_off_and_opts_in_only_with_one() {
    assert!(!lazy_from(None));
    assert!(!lazy_from(Some("")));
    assert!(!lazy_from(Some("0")));
    assert!(!lazy_from(Some("2")));
    assert!(!lazy_from(Some("true")));
    assert!(lazy_from(Some("1")));
    assert!(lazy_from(Some(" 1 ")));
    if std::env::var_os("VICTORY_WG_FOLD_LAZY").is_none() {
        assert!(!super::lazy_enabled());
    }
}

#[test]
fn lazy_sibling_is_queued_once_under_several_threads() {
    let reg = Arc::new(Registry::<()>::new());
    let queued = Arc::new(AtomicUsize::new(0));
    let seen_gen = Arc::new(Mutex::new(None));
    let q = Arc::clone(&queued);
    let sg = Arc::clone(&seen_gen);
    let expected_gen = reg.register_pending(pipe(BASE), 2, false, Box::new(move |generation| {
        q.fetch_add(1, Ordering::Relaxed);
        *sg.lock() = Some(generation);
    }));

    const THREADS: usize = 8;
    let barrier = Arc::new(Barrier::new(THREADS));
    let wins = Arc::new(AtomicUsize::new(0));
    let handles: Vec<_> = (0..THREADS)
        .map(|_| {
            let reg = Arc::clone(&reg);
            let barrier = Arc::clone(&barrier);
            let wins = Arc::clone(&wins);
            std::thread::spawn(move || {
                barrier.wait();
                if reg.queue_pending(pipe(BASE)) {
                    wins.fetch_add(1, Ordering::Relaxed);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }

    assert_eq!(queued.load(Ordering::Relaxed), 1);
    assert_eq!(wins.load(Ordering::Relaxed), 1);
    assert_eq!(*seen_gen.lock(), Some(expected_gen));
    assert_eq!(reg.counts(), (0, 0));
    assert!(reg.finish_pending(pipe(BASE), expected_gen, (), pipe(FOLDED)));
    assert_eq!(reg.counts(), (1, 0));
    assert_eq!(reg.lookup(pipe(BASE)).map(|b| b.folded), Some(pipe(FOLDED)));
}

#[test]
fn indirect_only_kernel_queues_none_and_counts_never_used() {
    let reg = Registry::<()>::new();
    let queued = Arc::new(AtomicUsize::new(0));
    let q = Arc::clone(&queued);
    reg.register_pending(pipe(BASE), 2, true, Box::new(move |_| {
        q.fetch_add(1, Ordering::Relaxed);
    }));

    let bound = reg.lookup_bound(pipe(BASE), vk::PipelineLayout::null(), false).expect("pending");
    assert_eq!(bound.binding.folded, vk::Pipeline::null());
    assert!(bound.binding.indirect);
    // Indirect dispatch never queues a pending sibling or marks direct use.
    assert_eq!(queued.load(Ordering::Relaxed), 0);
    assert_eq!(reg.counts(), (0, 0));

    // Ready sibling that only ever runs indirectly counts as never directly used.
    let eager = Registry::<()>::new();
    eager.register(pipe(BASE), (), pipe(FOLDED), 2, true);
    let (made, used) = eager.counts();
    assert_eq!((made, used, made.saturating_sub(used)), (1, 0, 1));
}

#[test]
fn base_is_used_while_sibling_is_pending_even_with_lazy_bind() {
    let reg = Registry::<()>::new();
    let generation = reg.register_pending(pipe(BASE), 2, false, Box::new(|_| {}));

    let mut bound = reg.lookup_bound(pipe(BASE), vk::PipelineLayout::null(), true).expect("pending");
    assert_eq!(bound.binding.folded, vk::Pipeline::null());
    assert!(!bound.deferred, "pending sibling must not defer the base bind");
    assert_eq!(bound.want(true), None);
    assert_eq!(bound.want(false), None);
    bound.invalidate();
    assert_eq!(bound.want(true), Some(pipe(BASE)), "must bind base, never null");

    assert!(reg.queue_pending(pipe(BASE)));
    assert!(reg.lookup_bound(pipe(BASE), vk::PipelineLayout::null(), true).is_none());

    assert!(reg.finish_pending(pipe(BASE), generation, (), pipe(FOLDED)));
    let mut ready = reg.lookup_bound(pipe(BASE), vk::PipelineLayout::null(), true).expect("ready");
    assert!(ready.deferred);
    assert!(!ready.direct_used);
    assert_eq!(ready.want(true), Some(pipe(FOLDED)));
    assert!(reg.note_direct_used(pipe(BASE)));
    assert!(!reg.note_direct_used(pipe(BASE)), "counted at most once");
    assert_eq!(reg.counts(), (1, 1));
    assert!(reg.lookup_bound(pipe(BASE), vk::PipelineLayout::null(), false).unwrap().direct_used);
}

#[test]
fn forgotten_or_reused_pending_sibling_rejects_stale_completion() {
    let reg = Registry::<()>::new();
    let g1 = reg.register_pending(pipe(BASE), 2, false, Box::new(|_| {}));
    assert!(reg.queue_pending(pipe(BASE)));
    reg.forget(pipe(BASE));
    assert!(!reg.finish_pending(pipe(BASE), g1, (), pipe(FOLDED)));
    assert_eq!(reg.counts(), (0, 0));

    let g2 = reg.register_pending(pipe(BASE), 2, false, Box::new(|_| {}));
    assert!(reg.queue_pending(pipe(BASE)));
    assert!(!reg.finish_pending(pipe(BASE), g1, (), pipe(FOLDED)));
    assert!(reg.finish_pending(pipe(BASE), g2, (), pipe(FOLDED2)));
    assert_eq!(reg.lookup(pipe(BASE)).map(|b| b.folded), Some(pipe(FOLDED2)));
    assert_eq!(reg.counts(), (1, 0));
}
