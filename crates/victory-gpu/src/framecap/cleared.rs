//! Which images the frame clears before it first uses them.

use std::collections::BTreeSet;

use victory_vulkan::capture::CmdRec;

/// Images whose first use in the frame is a clear: what they held before is
/// never read, so it is not kept.
pub(super) fn cleared_first(subs: &[Vec<CmdRec>]) -> BTreeSet<u64> {
    let (mut out, mut used, mut pass) = (BTreeSet::new(), BTreeSet::new(), Vec::<u64>::new());
    for c in subs.iter().flatten() {
        match c {
            CmdRec::BeginTarget { color, depth, .. } => {
                pass = color.iter().map(|a| a.0).chain(depth.iter().map(|a| a.0)).collect();
            }
            CmdRec::EndRendering => pass.clear(),
            CmdRec::ClearTarget { image, .. } if !used.contains(image) => {
                out.insert(*image);
            }
            CmdRec::ClearTarget { .. } => {}
            CmdRec::Draw { .. }
            | CmdRec::DrawIndexed { .. }
            | CmdRec::DrawIndirect { .. }
            | CmdRec::DrawIndirectCount { .. }
            | CmdRec::MultiDraw { .. }
            | CmdRec::MultiDrawIndexed { .. }
            | CmdRec::DrawMeshTasks { .. }
            | CmdRec::DrawMeshTasksIndirect { .. }
            | CmdRec::DrawMeshTasksIndirectCount { .. }
            | CmdRec::Dispatch { .. }
            | CmdRec::DispatchIndirect { .. } => used.extend(pass.iter().copied()),
            CmdRec::CopyImage { from, .. } | CmdRec::CopyImageRegion { from, .. } => {
                used.insert(*from);
            }
            CmdRec::CopyDepthFromImage { src_image, .. } => {
                used.insert(*src_image);
            }
            CmdRec::CopyImageToBuffer { image, .. } => {
                used.insert(*image);
            }
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_target_cleared_before_its_first_draw_needs_no_history() {
        let _serial = crate::test_serial::lock();
        let begin = |i| CmdRec::BeginTarget { color: vec![(i, i + 100, 37)], depth: None, extent: [4, 4], clear: [0.0; 4] };
        let clear = |i| CmdRec::ClearTarget { image: i, format: 37, value: victory_vulkan::capture::cmd::ClearRec::Color([0.0; 4]) };
        let draw = CmdRec::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 };
        let subs = vec![vec![
            begin(1), clear(1), draw.clone(), CmdRec::EndRendering, // cleared first
            begin(2), draw.clone(), clear(2), CmdRec::EndRendering, // drawn first: loaded
        ]];
        assert_eq!(cleared_first(&subs), BTreeSet::from([1]));
    }
}
