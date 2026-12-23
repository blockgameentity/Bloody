//! Pipeline preparation can wait on compilation. Keep these workers separate
//! from Vulkan recording, which runs under the recorder lock.
//! Snapshot title objects on the caller. Only owned recordings enter Rayon.
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};

use crate::object::This;
use crate::pipeline::{
    draw_state::{self, Draw, State},
    inject,
};
use rayon::prelude::*;
use victory_vulkan::stream::Stream;

fn parallel_prep_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_PARALLEL_PREP").is_some_and(|v| v == "1");
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

fn workers() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::thread::available_parallelism().ok()?.get();
        if n < 2 {
            return None;
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(n.min(4))
            .thread_name(|i| format!("list-prep-{i}"))
            .build()
            .inspect_err(|e| tracing::warn!(%e, "preparing command lists serially"))
            .ok()
    })
    .as_ref()
}

fn one(stream: Stream, own: Draw, nulls: &[Arc<State>]) -> Stream {
    if own.bind.is_none() {
        inject::edges::list_without_pipeline(&stream);
        return stream;
    }
    inject::passes(stream, &own, nulls)
}

pub(super) fn inject(mut streams: Vec<Stream>, lists: &[This]) -> Vec<Stream> {
    if parallel_prep_enabled()
        && crate::record::parallel::worthwhile(streams.iter().map(Stream::len))
        && let Some(pool) = workers()
    {
        let mut draws = Vec::with_capacity(lists.len());
        let mut nulls = Vec::with_capacity(lists.len());
        for (&list, stream) in lists.iter().zip(&streams) {
            let (d, n) = draw_state::snapshot_and_take_null_binds(list);
            if stream.is_empty() && n.is_empty() {
                draws.push(Draw::default());
            } else {
                draws.push(d);
            }
            nulls.push(n);
        }
        return pool.install(move || parallel(streams, draws, nulls));
    }
    for (stream, &list) in streams.iter_mut().zip(lists) {
        let (own, nulls) = draw_state::snapshot_and_take_null_binds(list);
        if stream.is_empty() && nulls.is_empty() {
            continue;
        }
        let taken = std::mem::take(stream);
        *stream = one(taken, own, &nulls);
    }
    streams
}

fn parallel(streams: Vec<Stream>, draws: Vec<Draw>, nulls: Vec<Vec<Arc<State>>>) -> Vec<Stream> {
    // All three producers are indexed, so collect preserves submission order.
    (streams, draws, nulls)
        .into_par_iter()
        .map(|(stream, draw, nulls)| one(stream, draw, &nulls))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_vulkan::stream::Command;

    #[test]
    fn workers_keep_list_boundaries_and_order() {
        let _serial = crate::test_serial::lock();
        let streams = (1..=16)
            .map(|x| Stream::from_commands(vec![Command::Dispatch { x, y: 1, z: 1 }]))
            .collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let out = pool.install(|| parallel(streams, vec![Draw::default(); 16], vec![vec![]; 16]));
        assert_eq!(out.len(), 16);
        for (i, stream) in out.iter().enumerate() {
            assert!(
                matches!(stream.commands(), [Command::Dispatch { x, .. }] if *x == i as u32 + 1)
            );
        }
    }

    #[test]
    fn serial_inject_mutates_in_place_and_skips_empty_lists() {
        let _serial = crate::test_serial::lock();
        let empty = Stream::new();
        let cmd_stream = Stream::from_commands(vec![Command::Dispatch { x: 7, y: 1, z: 1 }]);
        let streams = vec![empty, cmd_stream];
        let ptr_before = streams.as_ptr();
        let lists = [std::ptr::null(), std::ptr::null()];
        let out = inject(streams, &lists);
        assert_eq!(out.len(), 2);
        assert_eq!(out.as_ptr(), ptr_before, "serial path reuses outer Vec<Stream>");
        assert!(out[0].is_empty());
        assert!(matches!(out[1].commands(), [Command::Dispatch { x: 7, y: 1, z: 1 }]));
    }

    #[test]
    fn empty_stream_still_drains_null_binds() {
        let _serial = crate::test_serial::lock();
        let l = 0x7000usize as This;
        draw_state::edit(l, |d| d.topology = Some(4));
        draw_state::note_null_bind(l);
        let out = inject(vec![Stream::new()], &[l]);
        assert_eq!(out.len(), 1);
        assert!(out[0].is_empty());
        assert!(draw_state::take_null_binds(l).is_empty());
        draw_state::reset(l);
    }
}
