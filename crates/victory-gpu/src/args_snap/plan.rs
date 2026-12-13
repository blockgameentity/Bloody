//! Where the tiled-lighting argument snapshots go in a submission (pure).

use victory_vulkan::stream::{Command, Stream, handles};

/// Pipeline labels the plan looks for.
pub(crate) const RESET: &str = "CS_ResetMaterialTilesIndirectArgs";
/// The same kernel by hash, for a label that carries no name.
const RESET_HASH: &str = "a364ceef01ceb24d";
pub(crate) const CLASSIFIER: &str = "CS_MaterialTilesInitial";
const CLASSIFIER_HASH: &str = "9c6a0916b376a83f";
pub(crate) const TILE_DRAW: &str = "VS_TiledLighting";

/// Most draws snapshotted per point: 8 by default (d = 0, 30, 60, 1, 31, 61, 2, 32: classes 0..2 only);
/// `VICTORY_ARGS_SNAPSHOT_DRAWS=90` reaches every distinct (variant, class) argument entry, class 29 included
/// (d = 30 * A + B, A = 0..2: the Dir and NoDir pipelines of a material read the same entry).
pub(crate) fn max_draws() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_ARGS_SNAPSHOT_DRAWS").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}

/// Bytes of one `draw_indirect` argument structure.
const DRAW_ARGS: u64 = 16;

/// A range of argument memory: buffer, offset, bytes.
pub(crate) type Range = (handles::Buffer, u64, u64);

/// Where a snapshot is inserted: before the command at `(stream, index)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct At {
    pub stream: usize,
    pub index: usize,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Plan {
    /// The first dispatch after the reset kernel was bound: copy after it.
    pub after_reset: Option<At>,
    /// The first dispatch after `CS_MaterialTilesInitial` was bound.
    pub after_classifier: Option<At>,
    /// The first tiled-lighting indirect draw: copy before it.
    pub before_draw: Option<At>,
    /// What the tile draws read, first `max_draws()` distinct.
    pub ranges: Vec<Range>,
}

/// Finds the points in `streams`, labelling pipelines with `label`.
pub(crate) fn plan(streams: &[Stream], label: impl Fn(u64) -> Option<String>) -> Plan {
    let mut plan = Plan::default();
    let has = |raw: u64, needle: &str| label(raw).is_some_and(|l| l.contains(needle));
    let mut graphics = 0u64;
    let (mut reset_bound, mut classifier_bound) = (false, false);
    for (si, stream) in streams.iter().enumerate() {
        for (ci, command) in stream.commands().iter().enumerate() {
            match command {
                Command::BindPipeline { point, pipeline, .. } => {
                    let raw = handles::pipeline_raw(*pipeline);
                    if *point == handles::compute() {
                        reset_bound = has(raw, RESET) || has(raw, RESET_HASH);
                        classifier_bound = has(raw, CLASSIFIER) || has(raw, CLASSIFIER_HASH);
                    } else {
                        graphics = raw;
                    }
                }
                Command::Dispatch { .. } | Command::DispatchIndirect { .. }
                    if reset_bound && plan.after_reset.is_none() =>
                {
                    plan.after_reset = Some(At { stream: si, index: ci + 1 });
                }
                Command::Dispatch { .. } | Command::DispatchIndirect { .. }
                    if classifier_bound && plan.after_classifier.is_none() =>
                {
                    plan.after_classifier = Some(At { stream: si, index: ci + 1 });
                }
                Command::DrawIndirect { buffer, offset, count } if has(graphics, TILE_DRAW) => {
                    if plan.before_draw.is_none() {
                        plan.before_draw = Some(At { stream: si, index: ci });
                    }
                    let range = (*buffer, *offset, u64::from((*count).max(1)) * DRAW_ARGS);
                    if plan.ranges.len() < max_draws() && !plan.ranges.contains(&range) {
                        plan.ranges.push(range);
                    }
                }
                _ => {}
            }
        }
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bind(point: handles::Point, raw: u64) -> Command {
        Command::BindPipeline { point, pipeline: handles::pipeline(raw), layout: handles::no_layout() }
    }

    fn label(raw: u64) -> Option<String> {
        match raw {
            1 => Some("compute:tiled_lighting:CS_ResetMaterialTilesIndirectArgs_x".into()),
            2 => Some("compute:tiled_lighting:CS_MaterialTilesInitial_x".into()),
            3 => Some("vertex:VS_TiledLighting+pixel:TL_PS".into()),
            4 => Some("vertex:VS_Other+pixel:PS".into()),
            _ => None,
        }
    }

    #[test]
    fn the_first_dispatch_after_the_reset_and_the_first_tile_draw_are_the_points() {
        let _serial = crate::test_serial::lock();
        let b = handles::buffer(0x55);
        let mut s0 = Stream::new();
        s0.push(bind(handles::compute(), 2));
        s0.push(Command::Dispatch { x: 1, y: 1, z: 1 }); // not the reset
        s0.push(bind(handles::compute(), 1));
        s0.push(Command::Dispatch { x: 4, y: 1, z: 1 });
        s0.push(Command::Dispatch { x: 4, y: 1, z: 1 });
        let mut s1 = Stream::new();
        s1.push(bind(handles::graphics(), 4));
        s1.push(Command::DrawIndirect { buffer: b, offset: 0, count: 1 }); // another pipeline
        s1.push(bind(handles::graphics(), 3));
        s1.push(Command::DrawIndirect { buffer: b, offset: 0x20, count: 1 });
        s1.push(Command::DrawIndirect { buffer: b, offset: 0x40, count: 2 });
        s1.push(Command::DrawIndirect { buffer: b, offset: 0x20, count: 1 });
        let plan = plan(&[s0, s1], label);
        assert_eq!(plan.after_reset, Some(At { stream: 0, index: 4 }));
        assert_eq!(plan.after_classifier, Some(At { stream: 0, index: 2 }));
        assert_eq!(plan.before_draw, Some(At { stream: 1, index: 3 }));
        assert_eq!(plan.ranges, vec![(b, 0x20, 16), (b, 0x40, 32)]);
    }

    #[test]
    fn nothing_to_snapshot_without_the_kernels() {
        let _serial = crate::test_serial::lock();
        let mut s = Stream::new();
        s.push(bind(handles::compute(), 9));
        s.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        assert_eq!(plan(&[s], label), Plan::default());
    }
}
