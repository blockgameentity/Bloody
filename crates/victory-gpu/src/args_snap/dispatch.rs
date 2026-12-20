//! Copy the actual indirect grid before the selected compute dispatches.
//! Uses the bound Vulkan buffer and offset, even when the host view is stale.

use super::{Command, Point, Stream, handles, plan::{At, Range}};
use std::sync::OnceLock;

pub(super) fn filters() -> &'static [String] {
    static FILTERS: OnceLock<Vec<String>> = OnceLock::new();
    FILTERS.get_or_init(|| {
        std::env::var("VICTORY_ARGS_SNAPSHOT_COMPUTE").unwrap_or_default().split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| (1..=16).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_hexdigit()) && s != "0")
            .collect()
    })
}

pub(super) fn plan(streams: &[Stream], prefixes: &[String], label: impl Fn(u64) -> Option<String>) -> Vec<(At, Point, Range)> {
    let mut out = Vec::new();
    for (stream, commands) in streams.iter().enumerate() {
        let mut pipeline = None;
        for (index, cmd) in commands.commands().iter().enumerate() {
            match cmd {
                Command::BindPipeline { point, pipeline: p, .. } if *point == handles::compute() => {
                    pipeline = Some(handles::pipeline_raw(*p));
                }
                Command::DispatchIndirect { buffer, offset } => {
                    let Some(name) = pipeline.and_then(&label) else { continue };
                    let Some(hash) = name.strip_prefix("compute:").and_then(|s| s.get(..16)) else { continue };
                    if prefixes.iter().any(|p| hash.starts_with(p))
                        && let Ok(id) = u64::from_str_radix(hash, 16)
                    {
                        out.push((At { stream, index }, Point::BeforeDispatch(id), (*buffer, *offset, 12)));
                    }
                }
                _ => {}
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_each_selected_grid_at_its_bound_offset_and_stop_at_rebind() {
        let bind = |id| Command::BindPipeline { point: handles::compute(), pipeline: handles::pipeline(id), layout: handles::no_layout() };
        let buffer = handles::buffer(4);
        let grid = |offset| Command::DispatchIndirect { buffer, offset };
        let streams = [
            Stream::from_commands(vec![bind(1), grid(32), grid(96), bind(2), grid(64), bind(1)]),
            Stream::from_commands(vec![grid(0)]),
        ];
        let result = plan(&streams, &["7de7".into()], |id| (id == 1).then(|| "compute:7de70a3e90f83bf1(example)".into()));
        let point = Point::BeforeDispatch(0x7de70a3e90f83bf1);
        assert_eq!(result, [(At { stream: 0, index: 1 }, point, (buffer, 32, 12)), (At { stream: 0, index: 2 }, point, (buffer, 96, 12))]);
    }
}
