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
/// Buckets per summary group (1 GiB): [`Trap::any_watched`] skips a group whose count is 0.
const GROUP_SHIFT: u32 = 9;
const GROUP: usize = 1 << GROUP_SHIFT;

const FREE: u32 = 0;
const FILLING: u32 = 1;
const ASKED: u32 = 2;
const RESUME: u32 = 3;
const PASS: u32 = 4;
/// A service thread claimed the slot and is answering it (several service threads share one trap).
const SERVING: u32 = 5;

struct Slot {
    state: AtomicU32,
    addr: AtomicU64,
    /// The faulting thread holds a lock the service must not wait for.
    held: AtomicU32,
    /// [`Fault`] of the access, as the handler saw it.
    ctx: [AtomicU64; 4],
    /// What the service thread said about its answer ([`Answered`]): stamp time, thread, tag.
    meta: [AtomicU64; 2],
}

/// What a service thread tells the thread it answers, beside the yes/no: opaque to this crate (the critical-path
/// recorder takes the stamp, the fault path the tag). All 0 when the answer carries nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Answered {
    /// The answering thread's clock when it answered (0 = none).
    pub ns: u64,
    /// The answering thread's id on that clock.
    pub tid: u32,
    /// What kind of answer it was (the caller's own numbering, 0 = unsaid).
    pub tag: u32,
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
    /// Protected granules per group of [`GROUP`] buckets. A span question over many GiB of title
    /// memory (`readable_cap`, `host_may_read`) looked at every 2 MiB bucket: ~24k loads for the
    /// title's adjacent 24 GiB arenas, 20-50 us per `readable_end` (`b10`: 739k of them, 19.9 s).
    groups: Box<[AtomicU32]>,
    slots: [Slot; SLOTS],
    bell: sys::Bell,
    parked: AtomicU64,
    passed: AtomicU64,
    /// [`Trap::unprotected`] calls that found the bucket already at 0: a holder released more than it took
    /// (every one of them may have taken another holder's count; `devmem.trap.underflows`).
    underflows: AtomicU64,
}

impl Trap {
    pub fn new() -> std::io::Result<Trap> {
        let bell = sys::Bell::new()?;
        Ok(Trap {
            counts: (0..BUCKETS).map(|_| AtomicU16::new(0)).collect(),
            groups: (0..BUCKETS / GROUP).map(|_| AtomicU32::new(0)).collect(),
            slots: std::array::from_fn(|_| Slot { state: AtomicU32::new(FREE), addr: AtomicU64::new(0), held: AtomicU32::new(0), ctx: std::array::from_fn(|_| AtomicU64::new(0)), meta: [AtomicU64::new(0), AtomicU64::new(0)] }),
            bell,
            parked: AtomicU64::new(0),
            passed: AtomicU64::new(0),
            underflows: AtomicU64::new(0),
        })
    }

    #[inline]
    fn bucket(addr: u64) -> usize {
        (addr >> BUCKET_SHIFT) as usize & (BUCKETS - 1)
    }

    /// A granule at `addr` is now protected (call before the protection takes effect).
    pub fn protected(&self, addr: u64) {
        // The group first: a bucket counted is always inside a counted group.
        let b = Self::bucket(addr);
        self.groups[b >> GROUP_SHIFT].fetch_add(1, SeqCst);
        self.counts[b].fetch_add(1, SeqCst);
    }

    /// A granule at `addr` is accessible again (call after).
    pub fn unprotected(&self, addr: u64) {
        let b = Self::bucket(addr);
        // Explicit CAS loops avoid both MSRV 1.95 `try_update` and deprecated `fetch_update`.
        let mut cur = self.counts[b].load(SeqCst);
        let dec = loop {
            let Some(next) = cur.checked_sub(1) else {
                break false;
            };
            match self.counts[b].compare_exchange_weak(cur, next, SeqCst, SeqCst) {
                Ok(_) => break true,
                Err(seen) => cur = seen,
            }
        };
        if dec {
            let g = &self.groups[b >> GROUP_SHIFT];
            let mut gcur = g.load(SeqCst);
            while let Some(next) = gcur.checked_sub(1) {
                match g.compare_exchange_weak(gcur, next, SeqCst, SeqCst) {
                    Ok(_) => break,
                    Err(seen) => gcur = seen,
                }
            }
        } else {
            self.underflows.fetch_add(1, Relaxed);
        }
    }

    /// Whether any 2 MiB bucket that `start..end` touches holds a protected granule (the same
    /// answer as asking [`Trap::is_watched`] of every bucket, folding included), in at most one
    /// load per GiB of the span plus one per bucket of a group that holds any.
    #[inline]
    pub fn any_watched(&self, start: u64, end: u64) -> bool {
        let (first, last) = (start >> BUCKET_SHIFT, end.saturating_sub(1) >> BUCKET_SHIFT);
        if end <= start {
            return false;
        }
        if last - first >= BUCKETS as u64 - 1 {
            return self.groups.iter().any(|g| g.load(Relaxed) != 0);
        }
        let mut b = first;
        while b <= last {
            let i = b as usize & (BUCKETS - 1);
            if self.groups[i >> GROUP_SHIFT].load(Relaxed) == 0 {
                b += (GROUP - (i & (GROUP - 1))) as u64;
                continue;
            }
            if self.counts[i].load(Relaxed) != 0 {
                return true;
            }
            b += 1;
        }
        false
    }

    #[inline]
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
        self.on_fault_meta(addr, held, f).0
    }

    /// As [`Trap::on_fault_ctx`], also returning what the service thread said about its answer
    /// ([`Answered`]; all 0 for a fault that was not ours or was answered by `serve_once`/`serve_once_ctx`).
    pub fn on_fault_meta(&self, addr: u64, held: bool, f: Fault) -> (bool, Answered) {
        if !self.is_watched(addr) {
            return (false, Answered::default());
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
                let m = slot.meta[1].load(Relaxed);
                let said = Answered { ns: slot.meta[0].load(Relaxed), tid: m as u32, tag: (m >> 32) as u32 };
                slot.state.store(FREE, Release);
                if s == PASS {
                    self.passed.fetch_add(1, Relaxed);
                }
                return (s == RESUME, said);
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
        self.serve_once_meta(wait, |a, h, f| (answer(a, h, f), Answered::default()))
    }

    /// As [`Trap::serve_once_ctx`], the answer also saying something about itself ([`Answered`]) to the thread it
    /// resumes.
    pub fn serve_once_meta(&self, wait: bool, mut answer: impl FnMut(u64, bool, Fault) -> (bool, Answered)) -> usize {
        if wait {
            self.bell.wait();
        }
        let mut done = 0;
        for (i, s) in self.slots.iter().enumerate() {
            // Claimed before answering: with several service threads every asked slot has one owner.
            if s.state.load(Acquire) != ASKED || s.state.compare_exchange(ASKED, SERVING, AcqRel, Relaxed).is_err() {
                continue;
            }
            // Another slot is asked: wake a sibling server now, so a slow answer (a GPU wait, a gate)
            // holds up only its own faulting thread and not every thread queued behind it.
            if self.slots[i + 1..].iter().any(|o| o.state.load(Relaxed) == ASKED) {
                self.bell.ring();
            }
            let c = |i: usize| s.ctx[i].load(Relaxed);
            let f = Fault { rip: c(0), rsp: c(1), write: c(2) != 0, tid: c(3) };
            let (ok, said) = answer(s.addr.load(Relaxed), s.held.load(Relaxed) != 0, f);
            s.meta[0].store(said.ns, Relaxed);
            s.meta[1].store(u64::from(said.tid) | u64::from(said.tag) << 32, Relaxed);
            s.state.store(if ok { RESUME } else { PASS }, Release);
            sys::wake(&s.state);
            done += 1;
        }
        done
    }

    /// Wakes a blocked [`Trap::serve_once`] (shutdown).
    pub fn poke(&self) {
        self.bell.ring();
    }

    /// Releases that found nothing to release (see the field).
    pub fn underflows(&self) -> u64 {
        self.underflows.load(Relaxed)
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
    fn a_release_below_zero_is_counted_and_never_goes_negative() {
        let t = Trap::new().unwrap();
        t.protected(0x4000_0000);
        t.unprotected(0x4000_0000);
        assert_eq!(t.underflows(), 0);
        t.unprotected(0x4000_0000);
        assert_eq!(t.underflows(), 1);
        assert!(!t.is_watched(0x4000_0000));
        t.protected(0x4000_0000);
        assert!(t.is_watched(0x4000_0000), "the floor held: one protect is one count");
    }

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

    /// [`Trap::any_watched`] against asking every bucket, over spans from a page to the whole
    /// folded range, while granules are protected and unprotected.
    #[test]
    fn a_span_question_answers_as_every_bucket_would() {
        let t = Trap::new().unwrap();
        let brute = |s: u64, e: u64| (s >> BUCKET_SHIFT..e.div_ceil(1 << BUCKET_SHIFT)).any(|b| t.is_watched(b << BUCKET_SHIFT));
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut held = Vec::new();
        for round in 0..400 {
            if round % 3 == 0 || held.is_empty() {
                let g = (rnd() % (1 << 46)) & !0xffff;
                t.protected(g);
                held.push(g);
            } else if round % 3 == 1 {
                let g = held.swap_remove((rnd() % held.len() as u64) as usize);
                t.unprotected(g);
            }
            for _ in 0..20 {
                let s = rnd() % (1 << 46);
                let len = match rnd() % 4 {
                    0 => rnd() % 4096 + 1,
                    1 => rnd() % (64 << 30) + 1,
                    2 => rnd() % (4 << 40) + 1,
                    _ => 3 << 40,
                };
                assert_eq!(t.any_watched(s, s + len), brute(s, s + len), "{s:#x}+{len:#x}");
            }
            if let Some(&g) = held.last() {
                assert!(t.any_watched(g, g + 1) && t.any_watched(g.saturating_sub(40 << 30), g + (40 << 30)));
            }
        }
        for g in held.drain(..) {
            t.unprotected(g);
        }
        assert!(!t.any_watched(0, u64::MAX), "every count back to 0");
        // An unprotect of a granule never protected leaves the summary alone.
        t.protected(0x4000_0000);
        t.unprotected(0x9000_0000);
        assert!(t.any_watched(0x3000_0000, 0x5000_0000));
    }

    /// `readable_cap`'s question as `b10` asked it: an address inside the title's adjacent 24 GiB
    /// arenas, readable to their end, with a few VRAM pool granules protected elsewhere.
    /// `cargo nextest run -p victory-devmem --release --run-ignored only bench_span --no-capture`
    #[test]
    #[ignore = "timing: prints ns per span question, every bucket against the group summary"]
    fn bench_span_question() {
        let t = Trap::new().unwrap();
        let arena = 0x7f00_0000_0000u64 & ((1 << 40) - 1);
        for k in 0..64u64 {
            t.protected(0x30_0000_0000 + k * (8 << 20));
        }
        let every = |s: u64, e: u64| (s >> BUCKET_SHIFT..e.div_ceil(1 << BUCKET_SHIFT)).any(|b| t.is_watched(b << BUCKET_SHIFT));
        let n = 2000u64;
        let time = |f: &dyn Fn(u64, u64) -> bool| {
            let start = std::time::Instant::now();
            let mut hits = 0;
            for i in 0..n {
                let at = arena + (i * 0x1357_9000) % (24 << 30);
                hits += u64::from(f(at, arena + (48 << 30)));
            }
            (start.elapsed().as_nanos() as f64 / n as f64, hits)
        };
        let (old, h_old) = time(&every);
        let (new, h_new) = time(&|s, e| t.any_watched(s, e));
        assert_eq!(h_old, h_new);
        println!("span question (24-48 GiB readable): every bucket {old:.0} ns | group summary {new:.0} ns | x{:.0}", old / new);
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
