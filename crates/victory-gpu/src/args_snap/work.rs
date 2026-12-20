//! VICTORY_WORK_COUNTS=<shader hash prefixes> logs selected submitted work
//! before snapshot injection. Direct dimensions come from the title command.
//! Indirect counts are argument records or upper bounds, never inferred grids.
use super::{Command, Stream, handles};
use std::sync::{
    OnceLock,
    atomic::{AtomicU64, Ordering::Relaxed},
};

fn matches(label: &str, prefixes: &[String]) -> Option<u64> {
    label
        .split('+')
        .filter_map(|part| part.split_once(':')?.1.get(..16))
        .find_map(|hash| {
            if prefixes.iter().any(|prefix| hash.starts_with(prefix)) {
                u64::from_str_radix(hash, 16).ok()
            } else {
                None
            }
        })
}

pub(super) fn record(streams: &[Stream]) {
    static FILTER: OnceLock<Vec<String>> = OnceLock::new();
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let prefixes = FILTER.get_or_init(|| {
        std::env::var("VICTORY_WORK_COUNTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| {
                (1..=16).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_hexdigit()) && s != "0"
            })
            .collect()
    });
    if prefixes.is_empty() || LOGGED.load(Relaxed) >= super::max_logged() {
        return;
    }
    let frame = crate::frame::current();
    visit(
        streams,
        |p| matches(&crate::frame_dump::pipeline_label(p)?, prefixes),
        |hash, kind, dims| {
            if LOGGED.fetch_add(1, Relaxed) < super::max_logged() {
                tracing::info!(
                    "submitted-work|frame={frame}|hash={hash:016x}|{kind}|{}x{}x{}",
                    dims[0],
                    dims[1],
                    dims[2]
                );
            }
        },
    );
}

fn visit(
    streams: &[Stream],
    mut select: impl FnMut(u64) -> Option<u64>,
    mut emit: impl FnMut(u64, &'static str, [u64; 3]),
) {
    use Command::*;
    for stream in streams {
        let (mut graphics, mut compute) = (None, None);
        for cmd in stream.commands() {
            match cmd {
                BindPipeline {
                    point, pipeline, ..
                } => {
                    let pick = select(handles::pipeline_raw(*pipeline));
                    if *point == handles::compute() {
                        compute = pick;
                    } else if *point == handles::graphics() {
                        graphics = pick;
                    }
                }
                Dispatch { x, y, z } => {
                    if let Some(h) = compute {
                        emit(h, "dispatch", [*x as u64, *y as u64, *z as u64]);
                    }
                }
                DispatchIndirect { .. } => {
                    if let Some(h) = compute {
                        emit(h, "dispatch-indirect", [1; 3]);
                    }
                }
                _ => {
                    let Some(h) = graphics else { continue };
                    let (kind, n, instances) = match cmd {
                        Draw {
                            vertex_count,
                            instance_count,
                            ..
                        } => ("vertices", u64::from(*vertex_count), *instance_count),
                        DrawIndexed {
                            index_count,
                            instance_count,
                            ..
                        } => ("indices", u64::from(*index_count), *instance_count),
                        MultiDraw {
                            draws,
                            instance_count,
                            ..
                        } => (
                            "vertices",
                            draws.iter().map(|d| u64::from(d.vertex_count)).sum(),
                            *instance_count,
                        ),
                        MultiDrawIndexed {
                            draws,
                            instance_count,
                            ..
                        } => (
                            "indices",
                            draws.iter().map(|d| u64::from(d.index_count)).sum(),
                            *instance_count,
                        ),
                        DrawIndirect { count, .. } | DrawIndexedIndirect { count, .. } => {
                            ("indirect-records", u64::from(*count), 1)
                        }
                        DrawIndirectCount { max_count, .. }
                        | DrawIndexedIndirectCount { max_count, .. } => {
                            ("indirect-limit", u64::from(*max_count), 1)
                        }
                        _ => continue,
                    };
                    emit(h, kind, [n, u64::from(instances), 1]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stage_prefix_is_not_a_name_or_hash_suffix() {
        let label = "vertex:ea9d93920a58d245(VS)+pixel:4b0649022be16fe3(PS)";
        assert_eq!(
            matches(label, &["4b064902".into()]),
            Some(0x4b0649022be16fe3)
        );
        assert_eq!(matches(label, &["2be16fe3".into()]), None);
        assert_eq!(
            matches("compute:e72257eabafce4b8(tree)", &["e722".into()]),
            Some(0xe72257eabafce4b8)
        );
    }

    #[test]
    fn independent_bind_points_and_stream_boundaries() {
        let bind = |point, id| Command::BindPipeline {
            point,
            pipeline: handles::pipeline(id),
            layout: handles::no_layout(),
        };
        let draw = || Command::Draw {
            vertex_count: 21,
            instance_count: 3,
            first_vertex: 9,
            first_instance: 1,
        };
        let grid = || Command::Dispatch { x: 7, y: 8, z: 9 };
        let streams = [
            Stream::from_commands(vec![
                bind(handles::graphics(), 1),
                bind(handles::compute(), 2),
                grid(),
                draw(),
                bind(handles::graphics(), 3),
                draw(),
                grid(),
            ]),
            Stream::from_commands(vec![draw(), grid()]),
        ];
        let mut got = Vec::new();
        visit(
            &streams,
            |id| (id != 3).then_some(id),
            |h, k, d| got.push((h, k, d)),
        );
        assert_eq!(
            got,
            [
                (2, "dispatch", [7, 8, 9]),
                (1, "vertices", [21, 3, 1]),
                (2, "dispatch", [7, 8, 9])
            ]
        );
    }
}
