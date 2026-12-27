//! `VICTORY_RECORD_INPLACE` (default on; `=0` restores old pool-only dispatch; runtime, no warm): a parallel submission is recorded with its
//! longest list on the calling thread.
//!
//! Without it ([`super::Ring::record_zipped_at`]) the release worker hands every list to the `vk-record` threads
//! and sleeps until the last of them has finished: each submission pays for waking them and itself, also when all
//! but one list is a few commands. Here the caller records the longest list itself, wakes a worker only for another
//! list of [`OWN_TASK`] commands or more (short lists share one task, or go on the caller if they are too little to
//! be worth a wake-up). The slots, the lists, the order they are submitted in and what is recorded into each are
//! the same; only which thread records which differs (`inplace_tests` compares the calls).
//!
//! Counters `record_inplace.{submissions,spawned,inline}`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_core::ab::live::{self, Live};

use super::owned::{Slot, recording_pool};
use super::record::CommandBuffer;
use crate::device::Device;

/// A list this long is worth a task of its own.
const OWN_TASK: usize = 64;
/// Short lists together: below this the caller records them, a wake-up would cost as much.
const BUNDLE_MIN: usize = 2 * OWN_TASK;

static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
static SPAWNED: AtomicU64 = AtomicU64::new(0);
static INLINE: AtomicU64 = AtomicU64::new(0);

/// The switch (the in-run A/B's answer first).
pub fn enabled() -> bool {
    live::get(Live::RecordInPlace).unwrap_or_else(|| {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_RECORD_INPLACE").is_none_or(|v| v != "0"))
    })
}

/// `record_inplace.*`.
pub fn counts() -> [(&'static str, u64); 3] {
    [
        ("record_inplace.submissions", SUBMISSIONS.load(Relaxed)),
        ("record_inplace.spawned", SPAWNED.load(Relaxed)),
        ("record_inplace.inline", INLINE.load(Relaxed)),
    ]
}

/// Which lists the caller records, and which go to the workers, one `Vec` a task. Every index of `lengths` is
/// in exactly one place; the longest list is always the caller's.
pub(super) fn split(lengths: &[usize]) -> (Vec<usize>, Vec<Vec<usize>>) {
    // The first of the longest.
    let Some(longest) = (0..lengths.len()).rev().max_by_key(|&i| lengths[i]) else { return (Vec::new(), Vec::new()) };
    let mut mine = vec![longest];
    let mut tasks = Vec::new();
    let mut short = Vec::new();
    for (i, &len) in lengths.iter().enumerate() {
        if i == longest {
        } else if len >= OWN_TASK {
            tasks.push(vec![i]);
        } else {
            short.push(i);
        }
    }
    if short.iter().map(|&i| lengths[i]).sum::<usize>() >= BUNDLE_MIN {
        tasks.push(short);
    } else {
        mine.extend(short);
    }
    (mine, tasks)
}

/// Takes the slots and tasks of `list` out of `work`, each with its index.
fn claim<'a, S, T>(work: &mut [Option<(&'a mut S, &'a mut T)>], list: &[usize]) -> Vec<(usize, &'a mut S, &'a mut T)> {
    list.iter().filter_map(|&i| work.get_mut(i)?.take().map(|(s, t)| (i, s, t))).collect()
}

/// Records `tasks[i]` into `slots[i]` with `f(i, ..)`; `lengths[i]` says how much there is to record.
pub(super) fn record<T, F>(device: &Device, slots: &mut [Slot], tasks: &mut [T], lengths: &[usize], f: &F) -> Result<(), String>
where
    T: Send,
    F: Fn(usize, &mut T, &mut CommandBuffer<'_>) -> Result<(), String> + Sync,
{
    let (mine, spawned) = split(lengths);
    SUBMISSIONS.fetch_add(1, Relaxed);
    let away: usize = spawned.iter().map(Vec::len).sum();
    SPAWNED.fetch_add(away as u64, Relaxed);
    INLINE.fetch_add(mine.len() as u64, Relaxed);
    // The lists were planned under this thread's arm of an in-run A/B: they are recorded under it.
    let view = live::current();
    let mut work: Vec<Option<(&mut Slot, &mut T)>> = slots.iter_mut().zip(tasks.iter_mut()).map(Some).collect();
    let mine = claim(&mut work, &mine);
    let spawned: Vec<_> = spawned.iter().map(|list| claim(&mut work, list)).collect();
    // The failure of the lowest list.
    let failed: Mutex<Option<(usize, String)>> = Mutex::new(None);
    let run = |work: Vec<(usize, &mut Slot, &mut T)>| {
        for (i, slot, task) in work {
            if let Err(why) = slot.record(device, |commands| f(i, task, commands)) {
                let mut failed = failed.lock();
                if failed.as_ref().is_none_or(|(at, _)| i < *at) {
                    *failed = Some((i, why));
                }
                return;
            }
        }
    };
    match recording_pool() {
        Some(pool) if !spawned.is_empty() => pool.in_place_scope(|scope| {
            for task in spawned {
                let run = &run;
                scope.spawn(move |_| live::with(view, || run(task)));
            }
            run(mine);
        }),
        _ => {
            run(mine);
            spawned.into_iter().for_each(run);
        }
    }
    failed.into_inner().map_or(Ok(()), |(_, why)| Err(why))
}

#[cfg(test)]
#[path = "inplace_tests.rs"]
mod tests;
