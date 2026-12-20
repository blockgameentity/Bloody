//! Tests of `park::Trap` with several service threads and the faulting thread's hold flag (split from `park.rs`).

use super::park::*;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::SeqCst};

mod held_tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn the_service_is_told_when_the_faulting_thread_holds_a_lock() {
        let t = Arc::new(Trap::new().unwrap());
        t.protected(0x2_0000_0000);
        let seen = Arc::new(AtomicU32::new(9));
        let svc = {
            let (t, seen) = (t.clone(), seen.clone());
            std::thread::spawn(move || {
                t.serve_once(true, |_, held| {
                    seen.store(u32::from(held), SeqCst);
                    true
                })
            })
        };
        assert!(t.on_fault_held(0x2_0000_0000, true));
        svc.join().unwrap();
        assert_eq!(seen.load(SeqCst), 1);
    }
}

#[cfg(test)]
mod multi_tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    /// Ends the service threads: the doorbell is an eventfd (rings before a wait are one wake), so ring
    /// until each has seen `stop`.
    fn stop_all(t: &Trap, stop: &AtomicBool, svcs: Vec<std::thread::JoinHandle<()>>) {
        stop.store(true, SeqCst);
        for s in svcs {
            while !s.is_finished() {
                t.poke();
                std::thread::sleep(Duration::from_millis(1));
            }
            s.join().unwrap();
        }
    }

    /// Faulter X's answer waits for faulter Y to get through (the shape of a fault whose service waits
    /// on work another parked thread has to do first). `servers` threads answer; returns whether both
    /// faulters resumed within `limit`.
    fn run(servers: usize, limit: Duration) -> bool {
        let t = Arc::new(Trap::new().unwrap());
        t.protected(0xA000_0000);
        let y_through = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let svcs: Vec<_> = (0..servers)
            .map(|_| {
                let (t, y, stop) = (t.clone(), y_through.clone(), stop.clone());
                std::thread::spawn(move || {
                    while !stop.load(SeqCst) {
                        t.serve_once(true, |a, _| {
                            if a == 0xA000_0000 {
                                // X: waits for Y (bounded, so a stuck configuration still ends the test).
                                let began = Instant::now();
                                while !y.load(SeqCst) && began.elapsed() < Duration::from_secs(2) {
                                    std::thread::sleep(Duration::from_millis(1));
                                }
                            }
                            true
                        });
                    }
                })
            })
            .collect();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let x = {
            let (t, tx) = (t.clone(), done_tx.clone());
            std::thread::spawn(move || {
                assert!(t.on_fault(0xA000_0000));
                tx.send('x').unwrap();
            })
        };
        // Y faults once X is parked and being served.
        std::thread::sleep(Duration::from_millis(50));
        let y = {
            let (t, tx, flag) = (t.clone(), done_tx, y_through.clone());
            std::thread::spawn(move || {
                assert!(t.on_fault(0xA000_1000));
                flag.store(true, SeqCst);
                tx.send('y').unwrap();
            })
        };
        let began = Instant::now();
        let mut got = 0;
        while got < 2 && began.elapsed() < limit {
            if done_rx.recv_timeout(Duration::from_millis(10)).is_ok() {
                got += 1;
            }
        }
        let ok = got == 2;
        // Let everything finish whatever the verdict was, then stop the servers.
        y_through.store(true, SeqCst);
        x.join().unwrap();
        y.join().unwrap();
        stop_all(&t, &stop, svcs);
        ok
    }

    /// With one service thread a slow answer holds every other parked thread behind it (X waits for Y,
    /// Y waits for X: the 2 s bound ends it). Two service threads answer Y while X is in service.
    #[test]
    fn a_slow_answer_does_not_hold_up_the_other_faulting_threads() {
        assert!(!run(1, Duration::from_millis(600)), "one server: Y is stuck behind X's answer");
        assert!(run(2, Duration::from_secs(5)), "two servers: Y is served while X is");
    }

    /// Every asked slot has exactly one owner among several servers, and every faulter resumes once.
    #[test]
    fn several_servers_answer_each_fault_once() {
        let t = Arc::new(Trap::new().unwrap());
        t.protected(0xB000_0000);
        let answered = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let svcs: Vec<_> = (0..4)
            .map(|_| {
                let (t, n, stop) = (t.clone(), answered.clone(), stop.clone());
                std::thread::spawn(move || {
                    while !stop.load(SeqCst) {
                        t.serve_once(true, |_, _| {
                            n.fetch_add(1, SeqCst);
                            std::thread::sleep(Duration::from_micros(200));
                            true
                        });
                    }
                })
            })
            .collect();
        let faulters: Vec<_> = (0..32u64)
            .map(|i| {
                let t = t.clone();
                std::thread::spawn(move || {
                    for k in 0..20 {
                        assert!(t.on_fault(0xB000_0000 + (i * 20 + k) * 1024));
                    }
                })
            })
            .collect();
        for f in faulters {
            f.join().unwrap();
        }
        stop_all(&t, &stop, svcs);
        assert_eq!(answered.load(SeqCst), 32 * 20);
        assert_eq!(t.counts().0, 32 * 20);
    }
}

mod meta_tests {
    use super::*;
    use std::sync::Arc;

    /// What the service says about its answer reaches the thread it resumes; `serve_once`/`serve_once_ctx` say
    /// nothing, and a slot reused after a saying answer does not carry it over.
    #[test]
    fn the_answer_carries_the_stamp_and_tag_of_the_service_to_the_faulting_thread() {
        let t = Arc::new(Trap::new().unwrap());
        t.protected(0x6_0000_0000);
        let said = Answered { ns: 123_456, tid: 7, tag: 3 };
        let svc = {
            let t = t.clone();
            std::thread::spawn(move || t.serve_once_meta(true, |_, _, _| (true, said)))
        };
        let (ok, got) = t.on_fault_meta(0x6_0000_0000, false, Fault::default());
        svc.join().unwrap();
        assert!(ok);
        assert_eq!(got, said);
        let svc = {
            let t = t.clone();
            std::thread::spawn(move || t.serve_once_ctx(true, |_, _, _| false))
        };
        let (ok, got) = t.on_fault_meta(0x6_0000_1000, false, Fault::default());
        svc.join().unwrap();
        assert!(!ok);
        assert_eq!(got, Answered::default(), "a plain answer says nothing, and the slot's old words are gone");
        assert_eq!(t.on_fault_meta(0x1234_0000, false, Fault::default()), (false, Answered::default()), "not ours");
    }
}
