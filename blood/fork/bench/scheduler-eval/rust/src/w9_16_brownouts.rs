//! Brownout benchmarks w9..w16: identical work, metrics and checksums to the Blood, Go and C copies.

use crate::common::{fold, mix, now_ns, pct, spin, Pool, Region, Tally};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

fn bitrev12(mut v: u64) -> u64 {
    v &= 0xFFF;
    let mut r = 0u64;
    for _ in 0..12 {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

struct BoundedChan {
    mu: Mutex<(VecDeque<u64>, bool)>,
    not_empty: Condvar,
    not_full: Condvar,
    cap: usize,
}

impl BoundedChan {
    fn new(cap: usize) -> Arc<Self> {
        Arc::new(Self {
            mu: Mutex::new((VecDeque::with_capacity(cap), false)),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
            cap,
        })
    }
    fn try_send(&self, v: u64) -> bool {
        let mut g = self.mu.lock().unwrap();
        if g.1 || g.0.len() >= self.cap {
            return false;
        }
        g.0.push_back(v);
        self.not_empty.notify_one();
        true
    }
    fn send(&self, v: u64) -> bool {
        let mut g = self.mu.lock().unwrap();
        while !g.1 && g.0.len() >= self.cap {
            g = self.not_full.wait(g).unwrap();
        }
        if g.1 {
            return false;
        }
        g.0.push_back(v);
        self.not_empty.notify_one();
        true
    }
    fn recv(&self) -> Option<u64> {
        let mut g = self.mu.lock().unwrap();
        while g.0.is_empty() && !g.1 {
            g = self.not_empty.wait(g).unwrap();
        }
        let v = g.0.pop_front();
        if v.is_some() {
            self.not_full.notify_one();
        }
        v
    }
    fn drain(&self, out: &mut Vec<u64>) {
        let mut g = self.mu.lock().unwrap();
        out.extend(g.0.drain(..));
        self.not_full.notify_all();
    }
    fn close(&self) {
        let mut g = self.mu.lock().unwrap();
        g.1 = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }
}

pub fn w9(rt: bool, threads: usize, n: u64, head: &str) -> String {
    #[cfg(feature = "rt")]
    if rt {
        return w9_rt(threads, n, head);
    }
    let _ = (rt, threads);
    let mut region = Region::begin();
    region.built();
    let credits = BoundedChan::new(128);
    let done = Arc::new((Mutex::new(false), Condvar::new()));
    let completed = Arc::new(AtomicU64::new(0));
    let t_rec_start = Arc::new(AtomicU64::new(0));
    let t_rec_end = Arc::new(AtomicU64::new(0));
    let tally = Arc::new(Mutex::new(Tally::default()));
    let mut handles = Vec::with_capacity(n as usize + 1);
    for i in 0..n {
        let (cr, dn, co, te, ta) = (
            credits.clone(),
            done.clone(),
            completed.clone(),
            t_rec_end.clone(),
            tally.clone(),
        );
        handles.push(thread::spawn(move || {
            let c = cr.recv().unwrap_or(0);
            let v = if c != 0 { spin(i + 1, 4096) } else { 0 };
            ta.lock().unwrap().add(v);
            if co.fetch_add(1, Ordering::AcqRel) + 1 == n {
                te.store(now_ns(), Ordering::Release);
                *dn.0.lock().unwrap() = true;
                dn.1.notify_all();
            }
        }));
    }
    thread::sleep(Duration::from_millis(100));
    t_rec_start.store(now_ns(), Ordering::Release);
    let cr = credits.clone();
    handles.push(thread::spawn(move || {
        for i in 0..n {
            let _ = cr.send(i + 1);
        }
    }));
    let (mu, cv) = &*done;
    let deadline = now_ns() + 2_000_000_000;
    let mut g = mu.lock().unwrap();
    while !*g {
        let now = now_ns();
        if now >= deadline {
            let took = region.end();
            println!(
                "{head} status=TIMEOUT rpcs={n} completed={} {} checksum=0",
                completed.load(Ordering::Acquire),
                took.fields()
            );
            std::process::exit(3);
        }
        g = cv
            .wait_timeout(g, Duration::from_nanos(deadline - now))
            .unwrap()
            .0;
    }
    drop(g);
    for h in handles {
        let _ = h.join();
    }
    let took = region.end();
    let rs = t_rec_start.load(Ordering::Acquire);
    let re = t_rec_end.load(Ordering::Acquire);
    let rec_ns = re.saturating_sub(rs);
    format!(
        "status=OK rpcs={n} completed={n} recover_ns={rec_ns} {} checksum={}",
        took.fields(),
        tally.lock().unwrap().checksum()
    )
}

#[cfg(feature = "rt")]
fn w9_rt(threads: usize, n: u64, head: &str) -> String {
    let mut region = Region::begin();
    let runtime = crate::common::tokio_runtime(threads);
    region.built();
    let (ok, comp, rec_ns, ck) = runtime.block_on(async {
        let (tx, rx) = tokio::sync::mpsc::channel::<u64>(128);
        let rx = Arc::new(tokio::sync::Mutex::new(rx));
        let done = Arc::new(tokio::sync::Notify::new());
        let completed = Arc::new(AtomicU64::new(0));
        let t_rec_end = Arc::new(AtomicU64::new(0));
        let tally = Arc::new(Mutex::new(Tally::default()));
        let mut hs = Vec::with_capacity(n as usize + 1);
        for i in 0..n {
            let (rx, dn, co, te, ta) = (
                rx.clone(),
                done.clone(),
                completed.clone(),
                t_rec_end.clone(),
                tally.clone(),
            );
            hs.push(tokio::spawn(async move {
                let c = rx.lock().await.recv().await.unwrap_or(0);
                let v = if c != 0 { spin(i + 1, 4096) } else { 0 };
                ta.lock().unwrap().add(v);
                if co.fetch_add(1, Ordering::AcqRel) + 1 == n {
                    te.store(now_ns(), Ordering::Release);
                    dn.notify_waiters();
                }
            }));
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
        let rs = now_ns();
        hs.push(tokio::spawn(async move {
            for i in 0..n {
                let _ = tx.send(i + 1).await;
            }
        }));
        let mut notified = Box::pin(done.notified());
        notified.as_mut().enable();
        if completed.load(Ordering::Acquire) < n
            && tokio::time::timeout(Duration::from_secs(2), notified)
                .await
                .is_err()
        {
            return (false, completed.load(Ordering::Acquire), 0u64, 0u64);
        }
        for h in hs {
            let _ = h.await;
        }
        let re = t_rec_end.load(Ordering::Acquire);
        let ck = tally.lock().unwrap().checksum();
        (true, n, re.saturating_sub(rs), ck)
    });
    let took = region.end();
    if !ok {
        println!(
            "{head} status=TIMEOUT rpcs={n} completed={comp} {} checksum=0",
            took.fields()
        );
        std::process::exit(3);
    }
    format!(
        "status=OK rpcs={n} completed={n} recover_ns={rec_ns} {} checksum={ck}",
        took.fields()
    )
}

pub fn w10(rt: bool, threads: usize, waves: u64) -> String {
    const PER_WAVE: u64 = 512;
    let mut region = Region::begin();
    #[cfg(feature = "rt")]
    let (mut lats, acc) = if rt {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        region.built();
        let run_wave = |off: u64| -> u64 {
            let out: Vec<AtomicU64> = (0..PER_WAVE).map(|_| AtomicU64::new(0)).collect();
            pool.scope(|s| {
                for i in 0..PER_WAVE {
                    let out = &out;
                    s.spawn(move |_| {
                        out[i as usize].store(spin(off + i + 1, 8192), Ordering::Relaxed)
                    });
                }
            });
            out.iter().fold(0, |a, v| fold(a, v.load(Ordering::Relaxed)))
        };
        let mut acc = run_wave(0);
        let mut lats = Vec::with_capacity(waves as usize);
        let mut r2 = Region::begin();
        r2.built();
        region = r2;
        for w in 0..waves {
            let t0 = now_ns();
            let wa = run_wave((w + 1) * PER_WAVE);
            lats.push(now_ns() - t0);
            acc = fold(acc, wa);
        }
        (lats, acc)
    } else {
        w10_std(threads, waves, &mut region)
    };
    #[cfg(not(feature = "rt"))]
    let (mut lats, acc) = {
        let _ = rt;
        w10_std(threads, waves, &mut region)
    };
    let took = region.end();
    lats.sort_unstable();
    format!(
        "waves={waves} jobs={} wave_p50_ns={} wave_p99_ns={} wave_max_ns={} {} checksum={acc}",
        waves * PER_WAVE,
        pct(&lats, 50),
        pct(&lats, 99),
        lats[lats.len() - 1],
        took.fields()
    )
}

fn w10_std(threads: usize, waves: u64, region: &mut Region) -> (Vec<u64>, u64) {
    const PER_WAVE: u64 = 512;
    let pool = Pool::start(threads);
    region.built();
    let run_wave = |off: u64| -> u64 {
        let slots: Vec<_> = (0..PER_WAVE)
            .map(|i| pool.fork(move || spin(off + i + 1, 8192)))
            .collect();
        slots.iter().fold(0, |a, s| fold(a, pool.join(s)))
    };
    let mut acc = run_wave(0);
    *region = Region::begin();
    region.built();
    let mut lats = Vec::with_capacity(waves as usize);
    for w in 0..waves {
        let t0 = now_ns();
        let wa = run_wave((w + 1) * PER_WAVE);
        lats.push(now_ns() - t0);
        acc = fold(acc, wa);
    }
    pool.stop();
    (lats, acc)
}

pub fn w11(rt: bool, threads: usize, rounds: u64) -> String {
    #[cfg(feature = "rt")]
    if rt {
        return w11_rt(threads, rounds);
    }
    let _ = (rt, threads);
    let mut region = Region::begin();
    region.built();
    let mut lats = Vec::with_capacity(rounds as usize);
    let mut acc = 0u64;
    for r in 0..rounds {
        let ch = BoundedChan::new(8);
        for k in 0..8 {
            ch.try_send(r * 1000 + k + 1);
        }
        let tally = Arc::new(Mutex::new(Tally::default()));
        let ch_r = ch.clone();
        let reaper = thread::spawn(move || {
            thread::sleep(Duration::from_millis(250));
            ch_r.close();
        });
        let mut ws = Vec::with_capacity(24);
        for i in 0..24 {
            let (c, ta) = (ch.clone(), tally.clone());
            ws.push(thread::spawn(move || {
                let v = spin(r * 100 + i + 1, 16_384);
                if !c.send(v) {
                    ta.lock().unwrap().add(v);
                }
            }));
        }
        thread::sleep(Duration::from_millis(10));
        let t_cancel = now_ns();
        // `std::sync` channels have no separate cooperative cancel; wait for reaper close.
        for h in ws {
            let _ = h.join();
        }
        let t_exit = now_ns();
        let _ = reaper.join();
        let mut buf = Vec::new();
        ch.drain(&mut buf);
        let mut g = tally.lock().unwrap();
        for v in buf {
            g.add(v);
        }
        lats.push(t_exit.saturating_sub(t_cancel));
        acc = fold(acc, g.checksum());
    }
    let took = region.end();
    lats.sort_unstable();
    format!(
        "rounds={rounds} cancel_p50_ns={} cancel_p99_ns={} cancel_max_ns={} {} checksum={acc}",
        pct(&lats, 50),
        pct(&lats, 99),
        lats[lats.len() - 1],
        took.fields()
    )
}

#[cfg(feature = "rt")]
fn w11_rt(threads: usize, rounds: u64) -> String {
    let mut region = Region::begin();
    let runtime = crate::common::tokio_runtime(threads);
    region.built();
    let mut lats = Vec::with_capacity(rounds as usize);
    let mut acc = 0u64;
    for r in 0..rounds {
        let (dt, ck) = runtime.block_on(async {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<u64>(8);
            for k in 0..8 {
                let _ = tx.try_send(r * 1000 + k + 1);
            }
            let cancel = Arc::new(tokio::sync::Notify::new());
            let closed = Arc::new(tokio::sync::Notify::new());
            let tally = Arc::new(Mutex::new(Tally::default()));
            let cl_r = closed.clone();
            let reaper = thread::spawn(move || {
                thread::sleep(Duration::from_millis(250));
                cl_r.notify_waiters();
            });
            let mut ws = Vec::with_capacity(24);
            for i in 0..24 {
                let (tx, ta) = (tx.clone(), tally.clone());
                let mut ca_fut = Box::pin(cancel.clone().notified_owned());
                let mut cl_fut = Box::pin(closed.clone().notified_owned());
                ws.push(tokio::spawn(async move {
                    use std::future::Future;
                    use std::task::Poll;
                    let v = spin(r * 100 + i + 1, 16_384);
                    let mut send_fut = Box::pin(tx.send(v));
                    let rejected = std::future::poll_fn(|cx| {
                        if ca_fut.as_mut().poll(cx).is_ready() || cl_fut.as_mut().poll(cx).is_ready() {
                            return Poll::Ready(true);
                        }
                        match send_fut.as_mut().poll(cx) {
                            Poll::Ready(Ok(())) => Poll::Ready(false),
                            Poll::Ready(Err(_)) => Poll::Ready(true),
                            Poll::Pending => Poll::Pending,
                        }
                    })
                    .await;
                    if rejected {
                        ta.lock().unwrap().add(v);
                    }
                }));
            }
            drop(tx);
            tokio::time::sleep(Duration::from_millis(10)).await;
            let t_cancel = now_ns();
            cancel.notify_waiters();
            for h in ws {
                let _ = h.await;
            }
            let t_exit = now_ns();
            let _ = reaper.join();
            let mut g = tally.lock().unwrap();
            while let Ok(v) = rx.try_recv() {
                g.add(v);
            }
            (t_exit.saturating_sub(t_cancel), g.checksum())
        });
        lats.push(dt);
        acc = fold(acc, ck);
    }
    let took = region.end();
    lats.sort_unstable();
    format!(
        "rounds={rounds} cancel_p50_ns={} cancel_p99_ns={} cancel_max_ns={} {} checksum={acc}",
        pct(&lats, 50),
        pct(&lats, 99),
        lats[lats.len() - 1],
        took.fields()
    )
}

pub fn w12(rt: bool, threads: usize, n: u64, waves: u64) -> String {
    let mut region = Region::begin();
    let mut sub_lats = Vec::with_capacity((waves * n) as usize);
    let mut gaps = Vec::with_capacity((waves * (n / 32 + 1)) as usize);
    let mut acc = 0u64;
    #[cfg(feature = "rt")]
    if rt {
        let runtime = crate::common::tokio_runtime(threads);
        region.built();
        runtime.block_on(async {
            for w in 0..waves {
                let mut hs = Vec::with_capacity(n as usize);
                let mut last_ctl = now_ns();
                for i in 0..n {
                    let steps = if (i & 31) == 0 { 300_000 } else { 8192 };
                    let seed = w * 100_000 + i + 1;
                    let ts = now_ns();
                    hs.push(tokio::spawn(async move { spin(seed, steps) }));
                    sub_lats.push(now_ns() - ts);
                    if (i & 31) == 31 {
                        let now = now_ns();
                        gaps.push(now - last_ctl);
                        last_ctl = now;
                    }
                }
                let mut wa = 0u64;
                for h in hs {
                    wa = fold(wa, h.await.unwrap());
                }
                acc = fold(acc, wa);
            }
        });
        let took = region.end();
        sub_lats.sort_unstable();
        gaps.sort_unstable();
        return format!(
            "n={n} waves={waves} inline_runs=0 sub_p99_ns={} sub_max_ns={} gap_p99_ns={} gap_max_ns={} {} checksum={acc}",
            pct(&sub_lats, 99), sub_lats[sub_lats.len() - 1], pct(&gaps, 99), gaps[gaps.len() - 1], took.fields()
        );
    }
    let _ = rt;
    let pool = Pool::start(threads);
    region.built();
    for w in 0..waves {
        let mut slots = Vec::with_capacity(n as usize);
        let mut last_ctl = now_ns();
        for i in 0..n {
            let steps = if (i & 31) == 0 { 300_000 } else { 8192 };
            let seed = w * 100_000 + i + 1;
            let ts = now_ns();
            slots.push(pool.fork(move || spin(seed, steps)));
            sub_lats.push(now_ns() - ts);
            if (i & 31) == 31 {
                let now = now_ns();
                gaps.push(now - last_ctl);
                last_ctl = now;
            }
        }
        let wa = slots.iter().fold(0, |a, s| fold(a, pool.join(s)));
        acc = fold(acc, wa);
    }
    let took = region.end();
    pool.stop();
    sub_lats.sort_unstable();
    gaps.sort_unstable();
    format!(
        "n={n} waves={waves} inline_runs=0 sub_p99_ns={} sub_max_ns={} gap_p99_ns={} gap_max_ns={} {} checksum={acc}",
        pct(&sub_lats, 99), sub_lats[sub_lats.len() - 1], pct(&gaps, 99), gaps[gaps.len() - 1], took.fields()
    )
}

pub fn w13(rt: bool, threads: usize, use_lock: bool, rounds: u64) -> String {
    let mut region = Region::begin();
    let mus: [Arc<Mutex<u64>>; 4] = std::array::from_fn(|_| Arc::new(Mutex::new(0)));
    let mut lats = Vec::with_capacity((rounds * 64) as usize);
    let mut acc = 0u64;
    #[cfg(feature = "rt")]
    if rt {
        let runtime = crate::common::tokio_runtime(threads);
        region.built();
        runtime.block_on(async {
            for r in 0..rounds {
                let base = r * 100;
                let mut sh = Vec::with_capacity(4);
                for s in 0..4usize {
                    let m = mus[s].clone();
                    sh.push(tokio::spawn(async move {
                        if use_lock {
                            let mut g = m.lock().unwrap();
                            *g = spin(base + s as u64 + 1, 24_000_000);
                            *g
                        } else {
                            spin(base + s as u64 + 1, 24_000_000)
                        }
                    }));
                }
                let epoch = now_ns() + 5_000_000;
                let mut ph = Vec::with_capacity(64);
                for k in 0..64u64 {
                    let due = epoch + k * 1_000_000;
                    let now = now_ns();
                    if now < due {
                        tokio::time::sleep(Duration::from_nanos(due - now)).await;
                    }
                    ph.push(tokio::spawn(async move {
                        let v = spin(base + 10 + k, 1024);
                        (v, now_ns().saturating_sub(due))
                    }));
                }
                let s0 = sh.remove(0).await.unwrap();
                let s1 = sh.remove(0).await.unwrap();
                let s2 = sh.remove(0).await.unwrap();
                let s3 = sh.remove(0).await.unwrap();
                let mut a = fold(fold(fold(s0, s1), s2), s3);
                for h in ph {
                    let (v, lat) = h.await.unwrap();
                    lats.push(lat);
                    a = fold(a, v);
                }
                acc = fold(acc, a);
            }
        });
        let took = region.end();
        lats.sort_unstable();
        let mode = if use_lock { "lock" } else { "nolock" };
        return format!(
            "mode={mode} rounds={rounds} health_p50_ns={} health_p99_ns={} blackout_max_ns={} {} checksum={acc}",
            pct(&lats, 50), pct(&lats, 99), lats[lats.len() - 1], took.fields()
        );
    }
    let _ = (rt, threads);
    region.built();
    for r in 0..rounds {
        let base = r * 100;
        let mut sh = Vec::with_capacity(4);
        for s in 0..4usize {
            let m = mus[s].clone();
            sh.push(thread::spawn(move || {
                if use_lock {
                    let mut g = m.lock().unwrap();
                    *g = spin(base + s as u64 + 1, 24_000_000);
                    *g
                } else {
                    spin(base + s as u64 + 1, 24_000_000)
                }
            }));
        }
        let epoch = now_ns() + 5_000_000;
        let mut ph = Vec::with_capacity(64);
        for k in 0..64u64 {
            let due = epoch + k * 1_000_000;
            let now = now_ns();
            if now < due {
                thread::sleep(Duration::from_nanos(due - now));
            }
            ph.push(thread::spawn(move || {
                let v = spin(base + 10 + k, 1024);
                (v, now_ns().saturating_sub(due))
            }));
        }
        let s0 = sh.remove(0).join().unwrap();
        let s1 = sh.remove(0).join().unwrap();
        let s2 = sh.remove(0).join().unwrap();
        let s3 = sh.remove(0).join().unwrap();
        let mut a = fold(fold(fold(s0, s1), s2), s3);
        for h in ph {
            let (v, lat) = h.join().unwrap();
            lats.push(lat);
            a = fold(a, v);
        }
        acc = fold(acc, a);
    }
    let took = region.end();
    lats.sort_unstable();
    let mode = if use_lock { "lock" } else { "nolock" };
    format!(
        "mode={mode} rounds={rounds} health_p50_ns={} health_p99_ns={} blackout_max_ns={} {} checksum={acc}",
        pct(&lats, 50), pct(&lats, 99), lats[lats.len() - 1], took.fields()
    )
}

pub fn w14(rt: bool, threads: usize, waves: u64) -> String {
    let mut region = Region::begin();
    let mut first4 = Vec::with_capacity(waves as usize);
    let mut w_lats = Vec::with_capacity(waves as usize);
    let mut acc = 0u64;
    #[cfg(feature = "rt")]
    if rt {
        let runtime = crate::common::tokio_runtime(threads);
        region.built();
        runtime.block_on(async {
            for w in 0..waves {
                let gate = Arc::new(tokio::sync::Notify::new());
                let count = Arc::new(AtomicU64::new(0));
                let t4 = Arc::new(AtomicU64::new(0));
                let mut hs = Vec::with_capacity(48);
                for i in 0..48u64 {
                    let (g, c, t4) = (gate.clone(), count.clone(), t4.clone());
                    let fut = g.notified_owned();
                    hs.push(tokio::spawn(async move {
                        fut.await;
                        let v = spin(w * 100 + i + 1, 2_000_000);
                        if c.fetch_add(1, Ordering::AcqRel) + 1 == 4 {
                            t4.store(now_ns(), Ordering::Release);
                        }
                        v
                    }));
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
                let t_go = now_ns();
                gate.notify_waiters();
                let mut wa = 0u64;
                for h in hs {
                    wa = fold(wa, h.await.unwrap());
                }
                let done = now_ns();
                first4.push(t4.load(Ordering::Acquire).saturating_sub(t_go));
                w_lats.push(done.saturating_sub(t_go));
                acc = fold(acc, wa);
            }
        });
        let took = region.end();
        first4.sort_unstable();
        w_lats.sort_unstable();
        return format!(
            "waves={waves} subs=48 first4_p50_ns={} first4_p99_ns={} wave_p99_ns={} {} checksum={acc}",
            pct(&first4, 50), pct(&first4, 99), pct(&w_lats, 99), took.fields()
        );
    }
    let _ = (rt, threads);
    region.built();
    for w in 0..waves {
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let count = Arc::new(AtomicU64::new(0));
        let t4 = Arc::new(AtomicU64::new(0));
        let mut hs = Vec::with_capacity(48);
        for i in 0..48u64 {
            let (g, c, t4) = (gate.clone(), count.clone(), t4.clone());
            hs.push(thread::spawn(move || {
                let mut lock = g.0.lock().unwrap();
                while !*lock {
                    lock = g.1.wait(lock).unwrap();
                }
                drop(lock);
                let v = spin(w * 100 + i + 1, 2_000_000);
                if c.fetch_add(1, Ordering::AcqRel) + 1 == 4 {
                    t4.store(now_ns(), Ordering::Release);
                }
                v
            }));
        }
        thread::sleep(Duration::from_millis(15));
        let t_go = now_ns();
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        let mut wa = 0u64;
        for h in hs {
            wa = fold(wa, h.join().unwrap());
        }
        let done = now_ns();
        first4.push(t4.load(Ordering::Acquire).saturating_sub(t_go));
        w_lats.push(done.saturating_sub(t_go));
        acc = fold(acc, wa);
    }
    let took = region.end();
    first4.sort_unstable();
    w_lats.sort_unstable();
    format!(
        "waves={waves} subs=48 first4_p50_ns={} first4_p99_ns={} wave_p99_ns={} {} checksum={acc}",
        pct(&first4, 50), pct(&first4, 99), pct(&w_lats, 99), took.fields()
    )
}

pub fn w15(rt: bool, threads: usize, order: &str, waves: u64) -> String {
    const N: u64 = 4096;
    let mut region = Region::begin();
    let mut w_lats = Vec::with_capacity(waves as usize);
    let mut j_lats = Vec::with_capacity((waves * N) as usize);
    let mut acc = 0u64;
    #[cfg(feature = "rt")]
    if rt {
        let runtime = crate::common::tokio_runtime(threads);
        region.built();
        runtime.block_on(async {
            for w in 0..waves {
                let t0 = now_ns();
                let mut hs: Vec<Option<tokio::task::JoinHandle<u64>>> = (0..N)
                    .map(|i| Some(tokio::spawn(async move { spin(w * N + i + 1, 256) })))
                    .collect();
                let mut wa = 0u64;
                for k in 0..N {
                    let idx = match order {
                        "fifo" => k,
                        "rev" => N - 1 - k,
                        _ => bitrev12(k),
                    } as usize;
                    let tj = now_ns();
                    let v = hs[idx].take().unwrap().await.unwrap();
                    j_lats.push(now_ns() - tj);
                    wa = fold(wa, v);
                }
                w_lats.push(now_ns() - t0);
                acc = fold(acc, wa);
            }
        });
        let took = region.end();
        w_lats.sort_unstable();
        j_lats.sort_unstable();
        return format!(
            "order={order} waves={waves} n={N} wave_p50_ns={} wave_p99_ns={} join_p99_ns={} {} checksum={acc}",
            pct(&w_lats, 50), pct(&w_lats, 99), pct(&j_lats, 99), took.fields()
        );
    }
    let _ = rt;
    let pool = Pool::start(threads);
    region.built();
    for w in 0..waves {
        let t0 = now_ns();
        let slots: Vec<_> = (0..N)
            .map(|i| pool.fork(move || spin(w * N + i + 1, 256)))
            .collect();
        let mut wa = 0u64;
        for k in 0..N {
            let idx = match order {
                "fifo" => k,
                "rev" => N - 1 - k,
                _ => bitrev12(k),
            } as usize;
            let tj = now_ns();
            let v = pool.join(&slots[idx]);
            j_lats.push(now_ns() - tj);
            wa = fold(wa, v);
        }
        w_lats.push(now_ns() - t0);
        acc = fold(acc, wa);
    }
    let took = region.end();
    pool.stop();
    w_lats.sort_unstable();
    j_lats.sort_unstable();
    format!(
        "order={order} waves={waves} n={N} wave_p50_ns={} wave_p99_ns={} join_p99_ns={} {} checksum={acc}",
        pct(&w_lats, 50), pct(&w_lats, 99), pct(&j_lats, 99), took.fields()
    )
}

pub fn w16(rt: bool, threads: usize, do_drain: bool) -> String {
    const PER_PROD: u64 = 65_536;
    const EPOCHS: u64 = 10;
    let mut region = Region::begin();
    let mut pre = Vec::with_capacity(3);
    let mut post = Vec::with_capacity(6);
    let mut tally = Tally::default();
    #[cfg(feature = "rt")]
    if rt {
        let runtime = crate::common::tokio_runtime(threads);
        region.built();
        runtime.block_on(async {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<u64>(1024);
            for ep in 0..EPOCHS {
                if ep == 4 {
                    for k in 0..1024u64 {
                        let _ = tx.try_send(mix(0xBEEF0000 + k));
                    }
                    if do_drain {
                        let mut buf = Vec::with_capacity(1024);
                        while let Ok(v) = rx.try_recv() {
                            buf.push(v);
                        }
                        for v in buf {
                            tally.add(v);
                        }
                    } else {
                        for _ in 0..1024 {
                            tally.add(rx.recv().await.unwrap());
                        }
                    }
                }
                let t0 = now_ns();
                let mut hs = Vec::with_capacity(3);
                for p in 0..3u64 {
                    let tx = tx.clone();
                    let base = ep * 1_000_000 + p * PER_PROD + 1;
                    hs.push(tokio::spawn(async move {
                        for i in 0..PER_PROD {
                            let _ = tx.send(mix(base + i)).await;
                        }
                    }));
                }
                let mut ct = Tally::default();
                for _ in 0..(PER_PROD * 3) {
                    ct.add(rx.recv().await.unwrap());
                }
                for h in hs {
                    let _ = h.await;
                }
                let dt = now_ns() - t0;
                if (1..=3).contains(&ep) {
                    pre.push(dt);
                }
                if ep >= 4 {
                    post.push(dt);
                }
                tally.merge(ct);
            }
        });
        let took = region.end();
        pre.sort_unstable();
        post.sort_unstable();
        let (pm, qm) = (pre[pre.len() / 2], post[post.len() / 2]);
        let ratio = if pm > 0 { (qm * 1000) / pm } else { 0 };
        let mode = if do_drain { "drain" } else { "control" };
        return format!(
            "mode={mode} epochs={EPOCHS} pre_ns={pm} post_ns={qm} ratio_x1000={ratio} {} checksum={}",
            took.fields(), tally.checksum()
        );
    }
    let _ = (rt, threads);
    region.built();
    let ch = BoundedChan::new(1024);
    for ep in 0..EPOCHS {
        if ep == 4 {
            for k in 0..1024u64 {
                ch.try_send(mix(0xBEEF0000 + k));
            }
            if do_drain {
                let mut buf = Vec::with_capacity(1024);
                ch.drain(&mut buf);
                for v in buf {
                    tally.add(v);
                }
            } else {
                for _ in 0..1024 {
                    tally.add(ch.recv().unwrap());
                }
            }
        }
        let t0 = now_ns();
        let mut hs = Vec::with_capacity(3);
        for p in 0..3u64 {
            let c = ch.clone();
            let base = ep * 1_000_000 + p * PER_PROD + 1;
            hs.push(thread::spawn(move || {
                for i in 0..PER_PROD {
                    c.send(mix(base + i));
                }
            }));
        }
        let mut ct = Tally::default();
        for _ in 0..(PER_PROD * 3) {
            ct.add(ch.recv().unwrap());
        }
        for h in hs {
            let _ = h.join();
        }
        let dt = now_ns() - t0;
        if (1..=3).contains(&ep) {
            pre.push(dt);
        }
        if ep >= 4 {
            post.push(dt);
        }
        tally.merge(ct);
    }
    let took = region.end();
    pre.sort_unstable();
    post.sort_unstable();
    let (pm, qm) = (pre[pre.len() / 2], post[post.len() / 2]);
    let ratio = if pm > 0 { (qm * 1000) / pm } else { 0 };
    let mode = if do_drain { "drain" } else { "control" };
    format!(
        "mode={mode} epochs={EPOCHS} pre_ns={pm} post_ns={qm} ratio_x1000={ratio} {} checksum={}",
        took.fields(), tally.checksum()
    )
}