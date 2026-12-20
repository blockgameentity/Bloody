use std::sync::Arc;
use std::time::Duration;

use super::*;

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
    let l2 = lock.clone();
    let holder = std::thread::Builder::new()
        .name("placement-census".into())
        .spawn(move || {
            let g = l2.lock();
            std::thread::sleep(Duration::from_millis(60));
            drop(g);
        })
        .unwrap();
    std::thread::sleep(Duration::from_millis(15));
    let l3 = lock.clone();
    let waiter = std::thread::Builder::new()
        .name("devmem-svc-9".into())
        .spawn(move || drop(l3.lock()))
        .unwrap();
    holder.join().unwrap();
    waiter.join().unwrap();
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
