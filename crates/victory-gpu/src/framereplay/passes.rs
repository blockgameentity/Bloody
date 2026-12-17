//! `victory replay --inspect --passes`: the replay's `pass-NNN-<image>.png` numbering (distinct
//! first colour attachments, in first-use order) with the streams that drew into each, the draws,
//! every colour attachment, and the shader families bound there; a pass that binds a
//! `PS_DeferredTextured*` pixel shader is marked G-buffer (`MS_VS_Transform*` alone is not: the
//! AlphaPrepass meshes are `MS_VS_TransformAlphaPrepass`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

use victory_vulkan::capture::CmdRec;

#[derive(Default)]
pub struct Pass {
    pub streams: BTreeSet<usize>,
    pub draws: u64,
    /// Draws recorded under a null host pipeline (the pipeline was not made yet at capture).
    pub nulls: u64,
    pub attachments: Vec<u64>,
    /// Shader names (the part in parentheses of a pipeline label) with bind counts.
    pub shaders: BTreeMap<String, u64>,
}

impl Pass {
    pub fn gbuffer(&self) -> bool {
        self.shaders.keys().any(|n| n.starts_with("PS_DeferredTextured"))
    }
}

/// The names in a pipeline label: `mesh:<hash>(MS_X)+pixel:<hash>(PS_Y)` -> `MS_X`, `PS_Y`.
pub fn names(label: &str) -> Vec<String> {
    label.split('+').filter_map(|p| p.split_once('(').map(|(_, n)| n.trim_end_matches(')').to_owned())).collect()
}

pub(super) fn is_draw(c: &CmdRec) -> bool {
    matches!(
        c,
        CmdRec::Draw { .. }
            | CmdRec::DrawIndexed { .. }
            | CmdRec::DrawIndirect { .. }
            | CmdRec::DrawIndirectCount { .. }
            | CmdRec::DrawMeshTasks { .. }
            | CmdRec::DrawMeshTasksIndirect { .. }
            | CmdRec::DrawMeshTasksIndirectCount { .. }
            | CmdRec::MultiDraw { .. }
            | CmdRec::MultiDrawIndexed { .. }
    )
}

/// Passes in the replay's numbering; `labels` maps a pipeline handle to its label.
pub fn collect(subs: &[Vec<CmdRec>], labels: &HashMap<u64, String>) -> Vec<(u64, Pass)> {
    let mut order: Vec<u64> = Vec::new();
    let mut by: HashMap<u64, Pass> = HashMap::new();
    for (si, sub) in subs.iter().enumerate() {
        let (mut open, mut bound): (Option<u64>, Option<u64>) = (None, None);
        for c in sub {
            match c {
                CmdRec::BeginTarget { color, .. } => {
                    open = color.first().map(|a| a.0);
                    if let Some(raw) = open {
                        if !by.contains_key(&raw) {
                            order.push(raw);
                        }
                        let p = by.entry(raw).or_default();
                        p.streams.insert(si);
                        for a in color {
                            if !p.attachments.contains(&a.0) {
                                p.attachments.push(a.0);
                            }
                        }
                    }
                }
                CmdRec::EndRendering => open = None,
                CmdRec::BindPipeline { compute: false, pipeline, .. } => bound = Some(*pipeline),
                c if is_draw(c) => {
                    if let Some(p) = open.and_then(|raw| by.get_mut(&raw)) {
                        p.draws += 1;
                        p.nulls += u64::from(bound.is_none_or(|b| b == 0));
                        let label = bound.and_then(|b| labels.get(&b)).map_or("(no pipeline)", String::as_str);
                        for n in names(label) {
                            *p.shaders.entry(n).or_default() += 1;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    order.into_iter().filter_map(|raw| by.remove(&raw).map(|p| (raw, p))).collect()
}

/// The `--passes` report.
pub fn report(path: &std::path::Path) -> Result<String, String> {
    let open = super::open(path)?;
    let labels: HashMap<u64, String> = open.meta.pipelines.iter().map(|p| (p.handle, p.label.clone())).collect();
    let dims: HashMap<u64, (u32, u32, i32)> = open.meta.images.iter().map(|i| (i.handle, (i.width, i.height, i.format))).collect();
    let mut s = String::new();
    for (i, (raw, p)) in collect(&open.submissions, &labels).iter().enumerate() {
        let (w, h, f) = dims.get(raw).copied().unwrap_or_default();
        let streams: Vec<usize> = p.streams.iter().copied().collect();
        let span = match (streams.first(), streams.last()) {
            (Some(a), Some(b)) if a != b => format!("{a}..{b} ({} streams)", streams.len()),
            (Some(a), _) => format!("{a}"),
            _ => "-".into(),
        };
        let mut top: Vec<(&String, &u64)> = p.shaders.iter().collect();
        top.sort_by(|a, b| b.1.cmp(a.1));
        let top: Vec<String> = top.iter().take(4).map(|(n, k)| format!("{n} x{k}")).collect();
        let _ = writeln!(
            s,
            "pass-{i:03}-{raw:x}  {w}x{h} fmt {f}  {}streams {span}, {} draws ({} null-bound), {} attachments; {}",
            if p.gbuffer() { "G-BUFFER " } else { "" },
            p.draws,
            p.nulls,
            p.attachments.len(),
            top.join(", ")
        );
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_follow_the_replay_numbering_and_mark_the_gbuffer() {
        let _serial = crate::test_serial::lock();
        let begin = |raws: &[u64]| CmdRec::BeginTarget { color: raws.iter().map(|r| (*r, 0, 0)).collect(), depth: None, extent: [8, 8], clear: [0.0; 4] };
        let bind = |p| CmdRec::BindPipeline { compute: false, pipeline: p, layout: 1 };
        let mesh = CmdRec::DrawMeshTasks { x: 1, y: 1, z: 1 };
        let subs = vec![
            vec![begin(&[7]), bind(1), mesh.clone(), CmdRec::EndRendering, mesh.clone()],
            vec![begin(&[9, 10]), bind(2), mesh.clone(), mesh.clone(), CmdRec::EndRendering],
            vec![begin(&[7]), bind(1), mesh.clone(), CmdRec::EndRendering],
        ];
        let labels = HashMap::from([
            (1, "mesh:a(MS_VS_TransformAlphaPrepass)+pixel:b(PS_AlphaPrepass)".to_owned()),
            (2, "mesh:c(MS_VS_Transform)+pixel:d(PS_DeferredTextured)".to_owned()),
        ]);
        let p = collect(&subs, &labels);
        assert_eq!(p.iter().map(|(r, _)| *r).collect::<Vec<_>>(), [7, 9]);
        assert_eq!((p[0].1.draws, p[0].1.streams.len()), (2, 2), "a draw outside a pass is not counted");
        assert_eq!(p[0].1.nulls, 0);
        assert_eq!((p[1].1.draws, p[1].1.attachments.clone()), (2, vec![9, 10]));
        assert!(p[1].1.gbuffer() && !p[0].1.gbuffer());
        assert_eq!(names("compute:x"), Vec::<String>::new());
    }
}
