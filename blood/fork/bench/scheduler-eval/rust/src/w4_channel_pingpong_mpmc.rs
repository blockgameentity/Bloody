//! w4: bounded channels. `pingpong` times each 1:1 round trip over two capacity-1 channels;
//! `mpmc` pushes four producers' streams through one capacity-64 channel to four consumers.
//! Neither `std::sync::mpsc` nor `tokio::sync::mpsc` has a cloneable receiver, so the consumers
//! share the one receiver behind a mutex.

use crate::common::{fold, mix, now_ns, pct, Region, Tally, Took};
use std::sync::Arc;

const ROUNDS: u64 = 5000;
const PAIRS: u64 = 4;
const PER_PRODUCER: u64 = 25_000;
const CAP: usize = 64;

#[cfg(feature = "rt")]
mod rt {
    use super::*;
    use crate::common::tokio_runtime;
    use tokio::sync::{mpsc, Mutex};

    pub fn pingpong(threads: usize) -> (u64, Vec<u64>, Took) {
        let (req_tx, mut req_rx) = mpsc::channel::<u64>(1);
        let (resp_tx, mut resp_rx) = mpsc::channel::<u64>(1);
        let mut region = Region::begin();
        let rt = tokio_runtime(threads);
        region.built();
        let (acc, rtt) = rt.block_on(async {
            let ponger = tokio::spawn(async move {
                while let Some(v) = req_rx.recv().await {
                    resp_tx.send(mix(v)).await.unwrap();
                }
            });
            let pinger = tokio::spawn(async move {
                let mut rtt = Vec::with_capacity(ROUNDS as usize);
                let mut acc = 0;
                for i in 0..ROUNDS {
                    let sent = now_ns();
                    req_tx.send(i).await.unwrap();
                    let v = resp_rx.recv().await.unwrap();
                    rtt.push(now_ns() - sent);
                    acc = fold(acc, v);
                }
                (acc, rtt)
            });
            ponger.await.unwrap();
            pinger.await.unwrap()
        });
        (acc, rtt, region.end())
    }

    pub fn mpmc(threads: usize) -> (Tally, Took) {
        let (tx, rx) = mpsc::channel::<u64>(CAP);
        let rx = Arc::new(Mutex::new(rx));
        let mut region = Region::begin();
        let rt = tokio_runtime(threads);
        region.built();
        let total = rt.block_on(async {
            let mut producers = Vec::new();
            let mut consumers = Vec::new();
            // Producer and consumer alternate, so two running tasks are enough to move messages.
            for p in 0..PAIRS {
                let tx = tx.clone();
                producers.push(tokio::spawn(async move {
                    for i in 0..PER_PRODUCER {
                        tx.send(mix(p * PER_PRODUCER + i)).await.unwrap();
                    }
                }));
                let rx = rx.clone();
                consumers.push(tokio::spawn(async move {
                    let mut tally = Tally::default();
                    loop {
                        let next = rx.lock().await.recv().await;
                        match next {
                            Some(v) => tally.add(v),
                            None => break tally,
                        }
                    }
                }));
            }
            // Dropping the last sender closes the channel.
            drop(tx);
            for job in producers {
                job.await.unwrap();
            }
            let mut total = Tally::default();
            for job in consumers {
                total.merge(job.await.unwrap());
            }
            total
        });
        (total, region.end())
    }
}

#[cfg(not(feature = "rt"))]
mod rt {
    use super::*;

    pub fn pingpong(_: usize) -> (u64, Vec<u64>, Took) {
        unreachable!()
    }

    pub fn mpmc(_: usize) -> (Tally, Took) {
        unreachable!()
    }
}

fn std_pingpong() -> (u64, Vec<u64>, Took) {
    use std::sync::mpsc::sync_channel;
    let (req_tx, req_rx) = sync_channel::<u64>(1);
    let (resp_tx, resp_rx) = sync_channel::<u64>(1);
    let region = Region::begin();
    let ponger = std::thread::spawn(move || {
        while let Ok(v) = req_rx.recv() {
            resp_tx.send(mix(v)).unwrap();
        }
    });
    let pinger = std::thread::spawn(move || {
        let mut rtt = Vec::with_capacity(ROUNDS as usize);
        let mut acc = 0;
        for i in 0..ROUNDS {
            let sent = now_ns();
            req_tx.send(i).unwrap();
            let v = resp_rx.recv().unwrap();
            rtt.push(now_ns() - sent);
            acc = fold(acc, v);
        }
        (acc, rtt)
    });
    ponger.join().unwrap();
    let (acc, rtt) = pinger.join().unwrap();
    (acc, rtt, region.end())
}

fn std_mpmc() -> (Tally, Took) {
    use std::sync::mpsc::sync_channel;
    use std::sync::Mutex;
    let (tx, rx) = sync_channel::<u64>(CAP);
    let rx = Arc::new(Mutex::new(rx));
    let region = Region::begin();
    let mut producers = Vec::new();
    let mut consumers = Vec::new();
    // Producer and consumer alternate, so two running tasks are enough to move messages.
    for p in 0..PAIRS {
        let tx = tx.clone();
        producers.push(std::thread::spawn(move || {
            for i in 0..PER_PRODUCER {
                tx.send(mix(p * PER_PRODUCER + i)).unwrap();
            }
        }));
        let rx = rx.clone();
        consumers.push(std::thread::spawn(move || {
            let mut tally = Tally::default();
            loop {
                let next = rx.lock().unwrap().recv();
                match next {
                    Ok(v) => tally.add(v),
                    Err(_) => break tally,
                }
            }
        }));
    }
    // Dropping the last sender closes the channel.
    drop(tx);
    for job in producers {
        job.join().unwrap();
    }
    let mut total = Tally::default();
    for job in consumers {
        total.merge(job.join().unwrap());
    }
    (total, region.end())
}

pub fn run(rt: bool, threads: usize, mode: &str) -> String {
    if mode == "pingpong" {
        let (checksum, mut rtt, took) = if rt {
            rt::pingpong(threads)
        } else {
            std_pingpong()
        };
        rtt.sort_unstable();
        format!(
            "{} msgs={} p50_ns={} p99_ns={} checksum={checksum}",
            took.fields(),
            ROUNDS * 2,
            pct(&rtt, 50),
            pct(&rtt, 99)
        )
    } else {
        let (total, took) = if rt { rt::mpmc(threads) } else { std_mpmc() };
        format!(
            "{} msgs={} checksum={}",
            took.fields(),
            total.count,
            total.checksum()
        )
    }
}
