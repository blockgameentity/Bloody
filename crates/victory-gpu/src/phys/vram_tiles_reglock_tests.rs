use std::sync::Arc;
use std::time::Duration;

use super::*;

thread_local! {
    static START: std::cell::Cell<Option<std::sync::mpsc::Sender<()>>> =
        const { std::cell::Cell::new(None) };
}

/// Only the waiter under test has a sender. Signal after the failed try-lock,
/// once it has observed the holder and started its timer.
pub(super) fn wait_started() {
    if let Some(tx) = START.take() {
        tx.send(()).unwrap();
    }
}

fn contend(lock: Arc<RegLock>, holder: &str) {
    std::thread::Builder::new()
        .name(holder.into())
        .spawn(move || {
            let guard = lock.lock();
            let other = lock.clone();
            let (tx, rx) = std::sync::mpsc::channel();
            let waiter = std::thread::Builder::new()
                .name("devmem-svc-9".into())
                .spawn(move || {
                    START.set(Some(tx));
                    drop(other.lock());
                })
                .unwrap();
            rx.recv_timeout(Duration::from_secs(10)).expect("waiter reached the contended path");
            std::thread::sleep(Duration::from_millis(60));
            drop(guard);
            waiter.join().unwrap();
        })
        .unwrap()
        .join()
        .unwrap();
}

fn get(site: &str, what: &str) -> u64 {
    let mut out = Vec::new();
    push(&mut out);
    let key = format!("vram_tiles.reg.{site}.{what}");
    out.iter().find(|(k, _)| *k == key).map(|(_, v)| *v).expect("counter")
}

#[test]
fn a_waiter_is_charged_to_its_own_site_and_the_holder_to_its_own() {
    let lock = Arc::new(RegLock::default());
    let (w0, wait0, s0, held0) = (get("fault", "waits"), get("fault", "wait_us"), get("census", "scopes"), get("census", "held_us"));
    contend(lock, "placement-census");
    assert!(get("fault", "waits") > w0, "the fault server found the lock taken");
    assert!(get("fault", "wait_us") - wait0 >= 20_000, "it waited most of the hold");
    assert!(get("census", "scopes") > s0);
    assert!(get("census", "held_us") - held0 >= 50_000);
}

#[test]
fn a_scope_tags_an_unnamed_thread_and_a_named_one_keeps_its_name() {
    let lock = Arc::new(RegLock::default());
    let l = lock.clone();
    let (ops0, scopes0) = (get("keep_whole", "ops"), get("keep_whole", "scopes"));
    std::thread::spawn(move || {
        assert_eq!(current(), Site::Other);
        {
            let _s = scope(Site::KeepWhole);
            assert_eq!(current(), Site::KeepWhole);
            let _inner = scope(Site::Census);
            assert_eq!(current(), Site::KeepWhole, "the outer tag stays");
            drop(l.lock());
        }
        assert_eq!(current(), Site::Other);
    })
    .join()
    .unwrap();
    assert_eq!(get("keep_whole", "ops") - ops0, 1);
    assert_eq!(get("keep_whole", "scopes") - scopes0, 1);
    std::thread::Builder::new()
        .name("vram-promote".into())
        .spawn(|| {
            let _s = scope(Site::KeepWhole);
            assert_eq!(current(), Site::Promoter);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn try_lock_gives_the_registry_and_fails_while_it_is_held() {
    let lock = RegLock::default();
    let g = lock.lock();
    assert!(lock.try_lock().is_none());
    assert_eq!(g.len(), 0);
    drop(g);
    assert!(lock.try_lock().is_some());
}

#[test]
fn a_tag_names_the_site_without_an_operation_clock_and_a_scope_inside_it_keeps_the_tag() {
    let lock = Arc::new(RegLock::default());
    let l = lock.clone();
    let (ops0, scopes0, held_scopes0) = (get("remap", "ops"), get("remap", "scopes"), get("keep_whole", "ops"));
    std::thread::spawn(move || {
        {
            let _t = tag(Site::Remap);
            assert_eq!(current(), Site::Remap);
            let _inner = scope(Site::KeepWhole);
            assert_eq!(current(), Site::Remap, "the outer tag stays");
            drop(l.lock());
        }
        assert_eq!(current(), Site::Other, "the tag is gone with its guard");
        let _s = scope(Site::KeepWhole);
        let _t = tag(Site::Demote);
        assert_eq!(current(), Site::KeepWhole, "a tag inside a scope keeps the scope's site");
    })
    .join()
    .unwrap();
    assert_eq!(get("remap", "ops"), ops0, "a tag clocks no operation");
    assert_eq!(get("remap", "scopes") - scopes0, 1, "the lock was held under the tag's site");
    assert_eq!(get("keep_whole", "ops") - held_scopes0, 1, "only the real scope counted an op");
    std::thread::Builder::new()
        .name("devmem-svc-3".into())
        .spawn(|| {
            let _t = tag(Site::Cause);
            assert_eq!(current(), Site::Fault, "a named thread keeps its name");
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn every_site_has_a_counter_row() {
    let mut out = Vec::new();
    push(&mut out);
    for name in ["promoter", "finish", "fault", "keep_whole", "census", "remap", "backing_write", "exclude", "demote", "cause", "snapshot", "other"] {
        assert!(out.iter().any(|(k, _)| *k == format!("vram_tiles.reg.{name}.scopes")), "{name}");
    }
    assert_eq!(out.len(), 12 * 16);
}

/// `vram_tiles.reg.<waiter>.on_<holder>_us`: the wait is charged to the site that held the lock when it began.
#[test]
fn a_wait_is_charged_to_the_site_that_held_the_lock() {
    fn cell(waiter: &str, holder: &str) -> u64 {
        let mut out = Vec::new();
        push(&mut out);
        let key = format!("vram_tiles.reg.{waiter}.on_{holder}_us");
        out.iter().find(|(k, _)| *k == key).map_or(0, |(_, v)| *v)
    }
    let lock = Arc::new(RegLock::default());
    let before = (cell("fault", "promoter"), cell("fault", "census"));
    contend(lock, "vram-promote");
    assert!(cell("fault", "promoter") - before.0 >= 20_000, "charged to the promoter");
    assert_eq!(cell("fault", "census"), before.1, "and to no one else");
    assert_eq!(HOLDER.load(Relaxed), NO_HOLDER, "nobody holds it now");
}
