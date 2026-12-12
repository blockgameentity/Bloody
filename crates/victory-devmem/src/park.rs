//! The fault half that must be async-signal-safe: the SIGSEGV handler parks the
//! faulting thread on a futex while a service thread (not a signal context: it
//! may lock, allocate, talk to Vulkan) decides and does the work.
//!
//! Handler side ([`Trap::on_fault`]; Linux: SIGSEGV, Windows: the vectored exception handler):
//! one array lookup (`counts`, a 2 MiB bucket
//! count of protected granules; a miss costs nothing and the fault goes on to
//! the normal handler), claim a slot with a CAS, publish the address, `write` to an
//! eventfd (async-signal-safe), `futex_wait` for the answer. Never allocates, never
//! takes a lock.
//!
//! Service side ([`Trap::serve`], on its own thread): `read` the eventfd, answer every
//! filled slot with `answer(addr)` (`true` = retry the access, `false` = a real fault).

use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, Ordering::*};

use crate::park_sys as sys;

const SLOTS: usize = 64;
const BUCKETS: usize = 1 << 20;
const BUCKET_SHIFT: u32 = 21;

const FREE: u32 = 0;
const FILLING: u32 = 1;
const ASKED: u32 = 2;
const RESUME: u32 = 3;
const PASS: u32 = 4;

struct Slot {
    state: AtomicU32,
    addr: AtomicU64,
    /// The faulting thread holds a lock the service must not wait for.
    held: AtomicU32,
    /// [`Fault`] of the access, as the handler saw it.
    ctx: [AtomicU64; 4],
}

/// What the handler knows about a faulting access (all 0 when the platform hook gives no context).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fault {
    /// Instruction and stack pointer of the faulting thread.
    pub rip: u64,
    pub rsp: u64,
    /// The access wrote (x86 page-fault error code bit 1).
    pub write: bool,
    /// The faulting thread's kernel id (0 = unknown).
    pub tid: u64,
}

pub struct Trap {
    counts: Box<[AtomicU16]>,
    slots: [Slot; SLOTS],
    bell: sys::Bell,
    parked: AtomicU64,
    passed: AtomicU64,
}

impl Trap {
    pub fn new() -> std::io::Result<Trap> {
        let bell = sys::Bell::new()?;
        Ok(Trap {
            counts: (0..BUCKETS).map(|_| AtomicU16::new(0)).collect(),
            slots: std::array::from_fn(|_| Slot { state: AtomicU32::new(FREE), addr: AtomicU64::new(0), held: AtomicU32::new(0), ctx: std::array::from_fn(|_| AtomicU64::new(0)) }),
            bell,
            parked: AtomicU64::new(0),
            passed: AtomicU64::new(0),
        })
    }

    fn bucket(addr: u64) -> usize {
        (addr >> BUCKET_SHIFT) as usize & (BUCKETS - 1)
    }

    /// A granule at `addr` is now protected (call before the protection takes effect).
    pub fn protected(&self, addr: u64) {
        self.counts[Self::bucket(addr)].fetch_add(1, SeqCst);
    }

    /// A granule at `addr` is accessible again (call after).
    pub fn unprotected(&self, addr: u64) {
        let _ = self.counts[Self::bucket(addr)].fetch_update(SeqCst, SeqCst, |c| c.checked_sub(1));
    }

    pub fn is_watched(&self, addr: u64) -> bool {
        self.counts[Self::bucket(addr)].load(Relaxed) != 0
    }

    /// Signal-handler entry. `true`: retry the faulting access.
    pub fn on_fault(&self, addr: u64) -> bool {
        self.on_fault_held(addr, false)
    }

    /// As [`Trap::on_fault`]; `held`: this thread holds a lock the service thread could need
    /// (the service answers without waiting for it).
    pub fn on_fault_held(&self, addr: u64, held: bool) -> bool {
        self.on_fault_ctx(addr, held, Fault::default())
    }

    /// As [`Trap::on_fault_held`], with what the handler knows about the access (async-signal-safe:
    /// four relaxed stores).
    pub fn on_fault_ctx(&self, addr: u64, held: bool, f: Fault) -> bool {
        if !self.is_watched(addr) {
            return false;
        }
        let slot = 'claim: loop {
            for s in &self.slots {
                if s.state.compare_exchange(FREE, FILLING, AcqRel, Relaxed).is_ok() {
                    break 'claim s;
                }
            }
            // Every slot busy (64 threads parked): let the others finish.
            sys::yield_now();
        };
        slot.addr.store(addr, Relaxed);
        slot.held.store(u32::from(held), Relaxed);
        for (c, v) in slot.ctx.iter().zip([f.rip, f.rsp, u64::from(f.write), f.tid]) {
            c.store(v, Relaxed);
        }
        slot.state.store(ASKED, Release);
        self.parked.fetch_add(1, Relaxed);
        self.bell.ring();
        loop {
            let s = slot.state.load(Acquire);
            if s == RESUME || s == PASS {
                slot.state.store(FREE, Release);
                if s == PASS {
                    self.passed.fetch_add(1, Relaxed);
                }
                return s == RESUME;
            }
            sys::wait(&slot.state, s);
        }
    }

    /// One round of service: answers every asked slot. Blocks until woken when `wait`.
    pub fn serve_once(&self, wait: bool, mut answer: impl FnMut(u64, bool) -> bool) -> usize {
        self.serve_once_ctx(wait, |a, h, _| answer(a, h))
    }

    /// As [`Trap::serve_once`], with each access's [`Fault`].
    pub fn serve_once_ctx(&self, wait: bool, mut answer: impl FnMut(u64, bool, Fault) -> bool) -> usize {
        if wait {
            self.bell.wait();
        }
        let mut done = 0;
        for s in &self.slots {
            if s.state.load(Acquire) == ASKED {
                let c = |i: usize| s.ctx[i].load(Relaxed);
                let f = Fault { rip: c(0), rsp: c(1), write: c(2) != 0, tid: c(3) };
                let ok = answer(s.addr.load(Relaxed), s.held.load(Relaxed) != 0, f);
                s.state.store(if ok { RESUME } else { PASS }, Release);
                sys::wake(&s.state);
                done += 1;
            }
        }
        done
    }

    /// Wakes a blocked [`Trap::serve_once`] (shutdown).
    pub fn poke(&self) {
        self.bell.ring();
    }

    pub fn counts(&self) -> (u64, u64) {
        (self.parked.load(Relaxed), self.passed.load(Relaxed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn an_unwatched_address_costs_nothing_and_passes() {
        let t = Trap::new().unwrap();
        assert!(!t.on_fault(0x1234_0000));
        assert_eq!(t.counts(), (0, 0));
    }

    #[test]
    fn a_parked_thread_resumes_when_the_service_says_so() {
        let t = Arc::new(Trap::new().unwrap());
        t.protected(0x4000_0000);
        let served = Arc::new(AtomicU64::new(0));
        let svc = {
            let (t, served) = (t.clone(), served.clone());
            std::thread::spawn(move || {
                let n = t.serve_once(true, |a, _| {
                    served.store(a, SeqCst);
                    true
                });
                assert_eq!(n, 1);
            })
        };
        assert!(t.on_fault(0x4000_0123));
        svc.join().unwrap();
        assert_eq!(served.load(SeqCst), 0x4000_0123);
        assert_eq!(t.counts(), (1, 0));
    }

    /// The service learns who faulted and how (`VICTORY_VRAM_POOL` serves a read by our own code
    /// from a snapshot and demotes only for a write).
    #[test]
    fn the_service_sees_the_faulting_access() {
        let t = Arc::new(Trap::new().unwrap());
        t.protected(0x5000_0000);
        let f = Fault { rip: 0x7f00_1234, rsp: 0x7ffe_0000, write: true, tid: 4242 };
        let svc = {
            let t = t.clone();
            std::thread::spawn(move || {
                let mut seen = None;
                t.serve_once_ctx(true, |a, _, got| {
                    seen = Some((a, got));
                    true
                });
                seen
            })
        };
        assert!(t.on_fault_ctx(0x5000_0040, false, f));
        assert_eq!(svc.join().unwrap(), Some((0x5000_0040, f)));
        // A plain `on_fault` reports no context.
        let svc = {
            let t = t.clone();
            std::thread::spawn(move || {
                let mut seen = None;
                t.serve_once_ctx(true, |_, _, got| {
                    seen = Some(got);
                    true
                });
                seen
            })
        };
        assert!(t.on_fault(0x5000_0080));
        assert_eq!(svc.join().unwrap(), Some(Fault::default()));
    }

    #[test]
    fn a_foreign_answer_is_a_real_fault() {
        let t = Arc::new(Trap::new().unwrap());
        t.protected(0x8000_0000);
        let svc = {
            let t = t.clone();
            std::thread::spawn(move || t.serve_once(true, |_, _| false))
        };
        assert!(!t.on_fault(0x8000_0000));
        svc.join().unwrap();
        assert_eq!(t.counts(), (1, 1));
        t.unprotected(0x8000_0000);
        assert!(!t.is_watched(0x8000_0000));
    }

    #[test]
    fn many_threads_park_and_all_resume() {
        let t = Arc::new(Trap::new().unwrap());
        t.protected(0x1_0000_0000);
        let svc = {
            let t = t.clone();
            std::thread::spawn(move || {
                let mut total = 0;
                while total < 16 {
                    total += t.serve_once(true, |_, _| true);
                }
            })
        };
        let faulters: Vec<_> = (0..16)
            .map(|i| {
                let t = t.clone();
                std::thread::spawn(move || assert!(t.on_fault(0x1_0000_0000 + i * 4096)))
            })
            .collect();
        for f in faulters {
            f.join().unwrap();
        }
        svc.join().unwrap();
        assert_eq!(t.counts().0, 16);
    }
}

#[cfg(test)]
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
