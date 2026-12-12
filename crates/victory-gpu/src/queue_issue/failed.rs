//! What a failed submission was made of: the only record of which commands
//! were in flight when the card went away (moved from `crate::queue`).

use victory_vulkan::stream::Stream;

/// Logs the tail of each list of a submission that failed with `e`.
pub(super) fn log_failure(streams: &[Stream], lists: usize, e: &str) {
    // What the card was asked to run when it went away is the only
    // thing that says which command did it: the error names the call,
    // not the work, and the counts are what a reader needs to find the
    // kernel that faulted (`draw`/`dispatch` and their sizes).
    let commands: usize = streams.iter().map(|s| s.len()).sum();
    // What the card was asked to run, in order, for the lists of this
    // submission: the stream's own words, so the compile-time trace the
    // console's imports get has a Vulkan counterpart. The error names
    // the call that failed, never the command that made the GPU fault,
    // and a lost device then hides every later submission -- so this
    // tail is the only record of which work was in flight.
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        // An empty submission is a poll, not work: the first failures
        // after a lost device are the frame's own empty lists, and
        // logging those says nothing about which commands were in
        // flight. Only a submission with commands is worth a tail.
        static SAID: AtomicU64 = AtomicU64::new(0);
        if commands > 0 && SAID.fetch_add(1, Ordering::Relaxed) < 4 {
            let mut tail: Vec<String> = Vec::new();
            for (list, stream) in streams.iter().enumerate() {
                let mut words: Vec<String> = stream
                    .commands()
                    .iter()
                    .map(|c| match c {
                        victory_vulkan::stream::Command::Draw {
                            vertex_count,
                            instance_count,
                            ..
                        } => format!("draw({vertex_count}x{instance_count})"),
                        victory_vulkan::stream::Command::DrawIndexed {
                            index_count,
                            instance_count,
                            ..
                        } => format!("draw_indexed({index_count}x{instance_count})"),
                        victory_vulkan::stream::Command::Dispatch { x, y, z } => {
                            format!("dispatch({x}x{y}x{z})")
                        }
                        // The handles a draw reads through, so the tail
                        // says *which* memory was in flight and not
                        // only which call: a fault is an address, and
                        // the address is one of these.
                        victory_vulkan::stream::Command::BindVertexBuffers {
                            first,
                            buffers,
                        } => {
                            let each: Vec<String> = buffers
                                .iter()
                                .map(|(buffer, offset)| {
                                    format!("{buffer:?}@{offset:#x}")
                                })
                                .collect();
                            format!("bind_vertex_buffers({first}: {})", each.join(","))
                        }
                        victory_vulkan::stream::Command::BindIndexBuffer {
                            buffer,
                            offset,
                            ..
                        } => format!("bind_index_buffer({buffer:?}@{offset:#x})"),
                        victory_vulkan::stream::Command::BindPipeline {
                            pipeline,
                            layout,
                            ..
                        } => format!("bind_pipeline({pipeline:?} layout {layout:?})"),
                        victory_vulkan::stream::Command::BeginTarget {
                            color, depth, ..
                        } => {
                            let each: Vec<String> = color
                                .iter()
                                .map(|(image, view, format)| {
                                    format!("{image:?}/{view:?}/{format:?}")
                                })
                                .collect();
                            let deep = depth.map_or_else(String::new, |(i, v, f)| {
                                format!(" depth {i:?}/{v:?}/{f:?}")
                            });
                            format!("begin_target({}{deep})", each.join(","))
                        }
                        // What a draw is asked to do, so a
                        // submission that paints nothing says so:
                        // a count of `draw(3x1)` says a draw happened,
                        // not that it covered a pixel.
                        victory_vulkan::stream::Command::Draw {
                            vertex_count,
                            instance_count,
                            first_vertex,
                            ..
                        } => format!(
                            "draw({vertex_count}x{instance_count} first {first_vertex})"
                        ),
                        other => other.name().to_owned(),
                    })
                    .collect();
                // The end of the list is where a fault is: the last 24
                // commands of each list, in order.
                if words.len() > 24 {
                    words.drain(..words.len() - 24);
                }
                tail.push(format!("list {list}: {}", words.join(" ")));
            }
            tracing::warn!(commands, tail = ?tail, "the commands in flight when the card went away");
        }
    }
    tracing::warn!(
        %e,
        lists,
        commands,
        "the frame's Vulkan submission failed"
    );
}
