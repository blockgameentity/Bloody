//! Pipeline preparation can wait on compilation. Keep these workers separate
//! from Vulkan recording, which runs under the recorder lock.
//! Snapshot title objects on the caller. Only owned recordings enter Rayon.
use std::sync::{Arc, OnceLock};

use crate::object::This;
use crate::pipeline::{
    draw_state::{self, Draw, State},
    inject,
};
use rayon::prelude::*;
use victory_vulkan::stream::Stream;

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

fn one(stream: Stream, own: Draw, nulls: Vec<Arc<State>>) -> Stream {
    if own.bind.is_none() {
        inject::edges::list_without_pipeline(&stream);
        if nulls.is_empty() {
            return stream;
        }
    }
    inject::passes(stream, &own, &nulls)
}

pub(super) fn inject(
    streams: Vec<Stream>,
    lists: &[This],
    nulls: Vec<Vec<Arc<State>>>,
) -> Vec<Stream> {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("VICTORY_PARALLEL_PREP").is_some_and(|v| v == "1"))
        && crate::record::parallel::worthwhile(streams.iter().map(Stream::len))
        && let Some(pool) = workers()
    {
        let draws: Vec<_> = lists.iter().copied().map(draw_state::snapshot).collect();
        return pool.install(move || parallel(streams, draws, nulls));
    }
    streams
        .into_iter()
        .zip(lists)
        .zip(nulls)
        .map(|((stream, &list), nulls)| one(stream, draw_state::snapshot(list), nulls))
        .collect()
}

fn parallel(streams: Vec<Stream>, draws: Vec<Draw>, nulls: Vec<Vec<Arc<State>>>) -> Vec<Stream> {
    // All three producers are indexed, so collect preserves submission order.
    (streams, draws, nulls)
        .into_par_iter()
        .map(|(stream, draw, nulls)| one(stream, draw, nulls))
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
}
