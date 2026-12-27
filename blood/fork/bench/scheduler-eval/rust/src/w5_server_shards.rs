//! w5: the shape of a sharded server. Each shard blocks on its own request channel, one client
//! sends bursts and collects replies, and the main thread parks as the supervisor until the
//! last burst or the watchdog.

use crate::common::{now_ns, pct, spin, Msg, Region, Tally, Took};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

const BURSTS: u64 = 40;
const BURST: u64 = 64;
const IDLE_NS: u64 = 1_000_000;
const STEPS: u64 = 1024;
const CAP: usize = 64;
const WATCHDOG_NS: u64 = 2_000_000_000;

pub struct ClientOut {
    tally: Tally,
    lat: Vec<u64>,
    busy_ns: u64,
}

impl ClientOut {
    fn new() -> ClientOut {
        ClientOut {
            tally: Tally::default(),
            lat: Vec::with_capacity((BURSTS * BURST) as usize),
            busy_ns: 0,
        }
    }
}

enum Outcome {
    Done(ClientOut, Took),
    /// The watchdog fired with every task still alive and this many requests served.
    TimedOut(u64),
    /// A task panicked or ended before the client finished.
    Failed(String),
}

/// The watchdog fired: a task that has already ended is a failure, not a stall.
fn stalled(client_ended: bool, ended_shard: Option<usize>, served: u64) -> Outcome {
    match (client_ended, ended_shard) {
        (true, _) => Outcome::Failed("the client ended without its completion signal".into()),
        (false, Some(i)) => Outcome::Failed(format!("shard {i} ended before the client finished")),
        (false, None) => Outcome::TimedOut(served),
    }
}

#[cfg(feature = "rt")]
fn tokio_run(threads: usize, shards: usize) -> Outcome {
    use tokio::sync::{mpsc, oneshot};
    let served = Arc::new(AtomicU64::new(0));
    let (resp_tx, mut resp_rx) = mpsc::channel::<Msg>(CAP);
    let (done_tx, done_rx) = oneshot::channel::<()>();
    // A request is { id, send time }; its reply is { result, send time }.
    let (reqs, req_rxs): (Vec<_>, Vec<_>) = (0..shards).map(|_| mpsc::channel::<Msg>(CAP)).unzip();
    let mut region = Region::begin();
    let rt = crate::common::tokio_runtime(threads);
    region.built();
    let mut workers = Vec::with_capacity(shards);
    for mut req_rx in req_rxs {
        let resp_tx = resp_tx.clone();
        workers.push(rt.spawn(async move {
            while let Some(m) = req_rx.recv().await {
                resp_tx
                    .send(Msg {
                        a: spin(m.a + 1, STEPS),
                        b: m.b,
                    })
                    .await
                    .unwrap();
            }
        }));
    }
    drop(resp_tx);
    let counter = served.clone();
    let client = rt.spawn(async move {
        let mut out = ClientOut::new();
        for burst in 0..BURSTS {
            let begin = now_ns();
            for k in 0..BURST {
                let id = burst * BURST + k;
                reqs[(id % shards as u64) as usize]
                    .send(Msg { a: id, b: now_ns() })
                    .await
                    .unwrap();
            }
            for _ in 0..BURST {
                let m = resp_rx.recv().await.unwrap();
                out.lat.push(now_ns() - m.b);
                out.tally.add(m.a);
                counter.fetch_add(1, Ordering::Relaxed);
            }
            out.busy_ns += now_ns() - begin;
            tokio::time::sleep(Duration::from_nanos(IDLE_NS)).await;
        }
        drop(reqs);
        let _ = done_tx.send(());
        out
    });
    // The supervisor: the main thread parks in `block_on`, outside the worker pool.
    let waited = rt
        .block_on(async { tokio::time::timeout(Duration::from_nanos(WATCHDOG_NS), done_rx).await });
    if waited.is_err() {
        return stalled(
            client.is_finished(),
            workers.iter().position(|w| w.is_finished()),
            served.load(Ordering::Relaxed),
        );
    }
    let took = region.end();
    // Every task is joined, so a panic in any of them fails the run instead of vanishing.
    let joined = rt.block_on(async {
        let out = client.await.map_err(|e| format!("client: {e}"))?;
        for (i, worker) in workers.into_iter().enumerate() {
            worker.await.map_err(|e| format!("shard {i}: {e}"))?;
        }
        Ok(out)
    });
    match joined {
        Ok(out) => Outcome::Done(out, took),
        Err(why) => Outcome::Failed(why),
    }
}

#[cfg(not(feature = "rt"))]
fn tokio_run(_: usize, _: usize) -> Outcome {
    unreachable!()
}

fn panic_text(payload: Box<dyn std::any::Any + Send>) -> String {
    match payload.downcast::<String>() {
        Ok(text) => *text,
        Err(payload) => payload
            .downcast_ref::<&str>()
            .copied()
            .unwrap_or("panicked")
            .to_string(),
    }
}

fn std_run(shards: usize) -> Outcome {
    use std::sync::mpsc::{sync_channel, RecvTimeoutError};
    let served = Arc::new(AtomicU64::new(0));
    let (resp_tx, resp_rx) = sync_channel::<Msg>(CAP);
    let (done_tx, done_rx) = sync_channel::<()>(1);
    // A request is { id, send time }; its reply is { result, send time }.
    let (reqs, req_rxs): (Vec<_>, Vec<_>) = (0..shards).map(|_| sync_channel::<Msg>(CAP)).unzip();
    let region = Region::begin();
    let mut workers = Vec::with_capacity(shards);
    for req_rx in req_rxs {
        let resp_tx = resp_tx.clone();
        workers.push(std::thread::spawn(move || {
            while let Ok(m) = req_rx.recv() {
                resp_tx
                    .send(Msg {
                        a: spin(m.a + 1, STEPS),
                        b: m.b,
                    })
                    .unwrap();
            }
        }));
    }
    drop(resp_tx);
    let counter = served.clone();
    let client = std::thread::spawn(move || {
        let mut out = ClientOut::new();
        for burst in 0..BURSTS {
            let begin = now_ns();
            for k in 0..BURST {
                let id = burst * BURST + k;
                reqs[(id % shards as u64) as usize]
                    .send(Msg { a: id, b: now_ns() })
                    .unwrap();
            }
            for _ in 0..BURST {
                let m = resp_rx.recv().unwrap();
                out.lat.push(now_ns() - m.b);
                out.tally.add(m.a);
                counter.fetch_add(1, Ordering::Relaxed);
            }
            out.busy_ns += now_ns() - begin;
            std::thread::sleep(Duration::from_nanos(IDLE_NS));
        }
        drop(reqs);
        let _ = done_tx.send(());
        out
    });
    if done_rx.recv_timeout(Duration::from_nanos(WATCHDOG_NS)) == Err(RecvTimeoutError::Timeout) {
        return stalled(
            client.is_finished(),
            workers.iter().position(|w| w.is_finished()),
            served.load(Ordering::Relaxed),
        );
    }
    let took = region.end();
    // Every thread is joined, so a panic in any of them fails the run instead of vanishing.
    let out = match client.join() {
        Ok(out) => out,
        Err(payload) => return Outcome::Failed(format!("client: {}", panic_text(payload))),
    };
    for (i, worker) in workers.into_iter().enumerate() {
        if let Err(payload) = worker.join() {
            return Outcome::Failed(format!("shard {i}: {}", panic_text(payload)));
        }
    }
    Outcome::Done(out, took)
}

pub fn run(rt: bool, threads: usize, shards: usize, head: &str) -> String {
    let start = now_ns();
    match if rt {
        tokio_run(threads, shards)
    } else {
        std_run(shards)
    } {
        Outcome::Done(mut out, took) => {
            out.lat.sort_unstable();
            format!(
                "{} shards={shards} status=OK served={} busy_ns={} p50_ns={} p99_ns={} checksum={}",
                took.fields(),
                out.tally.count,
                out.busy_ns,
                pct(&out.lat, 50),
                pct(&out.lat, 99),
                out.tally.checksum()
            )
        }
        Outcome::TimedOut(served) => {
            println!(
                "{head} shards={shards} status=TIMEOUT served={served} elapsed_ns={} checksum=0",
                now_ns() - start
            );
            std::process::exit(3);
        }
        Outcome::Failed(why) => {
            eprintln!("scheduler-eval: w5: {why}");
            std::process::exit(1);
        }
    }
}
