//! `--split`: a stream cut into one submission per render pass and per command outside a pass,
//! so a stream that runs past the bound names the command that did. Each piece is preceded by
//! the state commands bound before it in the same stream (pipelines, descriptor offsets, push
//! constants, dynamic state, vertex/index buffers), the latest of each kind, so it runs as it
//! would have in the whole stream. Barriers go with the piece that follows them.

use std::collections::HashMap;

use victory_vulkan::capture::CmdRec;
use victory_vulkan::capture::cmd::DynRec;

/// What a state command sets, so a later one of the same key replaces it.
fn state_key(c: &CmdRec) -> Option<String> {
    Some(match c {
        CmdRec::BindPipeline { compute, .. } => format!("pipe{compute}"),
        CmdRec::PushConstants { stages, offset, .. } => format!("push{stages}:{offset}"),
        CmdRec::SetDescriptorOffsets { compute, first_set, .. } => format!("offs{compute}:{first_set}"),
        CmdRec::BindDescriptorSets { compute, first_set, .. } => format!("sets{compute}:{first_set}"),
        CmdRec::PushDescriptorBuffer { compute, set, binding, .. } => format!("pdb{compute}:{set}:{binding}"),
        CmdRec::SetViewport(_) => "viewport".into(),
        CmdRec::SetScissor(_) => "scissor".into(),
        CmdRec::SetStencilReference(_) => "stencilref".into(),
        CmdRec::BindVertexBuffers { first, .. } => format!("vb{first}"),
        CmdRec::BindIndexBuffer { .. } => "ib".into(),
        CmdRec::Dynamic(d) => match d {
            DynRec::BlendEnable { first, .. } => format!("blend_en{first}"),
            DynRec::BlendEquation { first, .. } => format!("blend_eq{first}"),
            DynRec::WriteMask { first, .. } => format!("wmask{first}"),
            DynRec::BindVertexBuffers2 { first, .. } => format!("vb{first}"),
            other => format!("dyn:{:?}", std::mem::discriminant(other)),
        },
        _ => return None,
    })
}

/// The pieces of `sub`: `(prefix, own)` command indices, the prefix being the latest state
/// command of each kind bound before the piece starts. Every command is in exactly one `own`.
pub fn segments(sub: &[CmdRec]) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut out = Vec::new();
    let mut state: HashMap<String, usize> = HashMap::new();
    let mut own: Vec<usize> = Vec::new();
    let mut prefix_at_start: Vec<usize> = Vec::new();
    let mut in_pass = false;
    let snapshot = |state: &HashMap<String, usize>| {
        let mut v: Vec<usize> = state.values().copied().collect();
        v.sort_unstable();
        v
    };
    for (i, c) in sub.iter().enumerate() {
        if own.is_empty() {
            prefix_at_start = snapshot(&state);
        }
        own.push(i);
        if let Some(k) = state_key(c) {
            state.insert(k, i);
            continue;
        }
        match c {
            CmdRec::BeginTarget { .. } => in_pass = true,
            CmdRec::EndRendering => {
                in_pass = false;
                out.push((std::mem::take(&mut prefix_at_start), std::mem::take(&mut own)));
            }
            CmdRec::Barrier(_) | CmdRec::BeginConditional { .. } | CmdRec::EndConditional => {}
            _ if !in_pass => out.push((std::mem::take(&mut prefix_at_start), std::mem::take(&mut own))),
            _ => {}
        }
    }
    if !own.is_empty() {
        out.push((prefix_at_start, own));
    }
    // A piece's own state commands are already in it: keep the prefix to what came before.
    for (prefix, own) in &mut out {
        let first = own.first().copied().unwrap_or(0);
        prefix.retain(|p| *p < first);
    }
    out
}

/// A piece's name: `stream.first-last` with its draws and dispatches and the pipeline bound for
/// the first of them, e.g. `189.248-252 dispatch x1 compute:276aff95acea8f4e`.
pub fn describe(si: usize, own: &[usize], sub: &[CmdRec], meta: &victory_vulkan::capture::Meta) -> String {
    let (Some(first), Some(last)) = (own.first(), own.last()) else { return format!("{si}") };
    let work: Vec<usize> = own.iter().copied().filter(|i| matches!(sub[*i].name(), n if n.starts_with("draw") || n.starts_with("dispatch") || n.starts_with("multi_draw"))).collect();
    let Some(w) = work.first() else { return format!("{si}.{first}-{last}") };
    let compute = sub[*w].name().starts_with("dispatch");
    let bound = sub[..*w].iter().rev().find_map(|c| match c {
        CmdRec::BindPipeline { compute: c, pipeline, .. } if *c == compute => Some(*pipeline),
        _ => None,
    });
    let label = bound.and_then(|b| meta.pipelines.iter().find(|p| p.handle == b)).map_or("(null pipeline)", |p| p.label.as_str());
    format!("{si}.{first}-{last} {} x{} {label}", sub[*w].name(), work.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_splits_at_passes_and_commands_outside_them() {
        let _serial = crate::test_serial::lock();
        let bind = |compute, p| CmdRec::BindPipeline { compute, pipeline: p, layout: 1 };
        let sets = |compute, o| CmdRec::BindDescriptorSets { compute, layout: 1, first_set: 0, sets: vec![9], dynamic_offsets: vec![o] };
        let mesh = CmdRec::DrawMeshTasks { x: 1, y: 1, z: 1 };
        let begin = CmdRec::BeginTarget { color: vec![(7, 0, 0)], depth: None, extent: [8, 8], clear: [0.0; 4] };
        let sub = vec![
            bind(true, 1),                              // 0
            sets(true, 0x400),                          // 1
            CmdRec::Dispatch { x: 1, y: 1, z: 1 },      // 2
            CmdRec::Barrier(vec![]),                    // 3
            bind(true, 2),                              // 4
            CmdRec::Dispatch { x: 2, y: 1, z: 1 },      // 5
            begin,                                      // 6
            bind(false, 3),                             // 7
            sets(false, 0x800),                         // 8
            mesh.clone(),                               // 9
            mesh,                                       // 10
            CmdRec::EndRendering,                       // 11
            CmdRec::Dispatch { x: 3, y: 1, z: 1 },      // 12
        ];
        let s = segments(&sub);
        let owns: Vec<Vec<usize>> = s.iter().map(|(_, o)| o.clone()).collect();
        assert_eq!(owns, vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8, 9, 10, 11], vec![12]]);
        assert_eq!(s[1].0, vec![0, 1], "the second dispatch gets the first bind and sets ...");
        assert_eq!(s[3].0, vec![1, 4, 7, 8], "... and the last one the latest of each kind");
        let all: usize = owns.iter().map(Vec::len).sum();
        assert_eq!(all, sub.len(), "every command once");
    }
}
